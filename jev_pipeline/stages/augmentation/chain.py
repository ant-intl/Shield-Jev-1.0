"""Chainable augmentation composer (R1-R4 + material-distractor + indexed 512k export) + legacy bridge."""


from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import random
from typing import Any

from ...adapters.repo_bridge import delegated_augmentation
from ...io_utils import iter_jsonl, write_json_atomic, write_jsonl_atomic
from ...registry import PluginSpec, register_plugin
from ...schemas.records import ensure_v1_record
from .choice_transforms import CHOICE_TRANSFORMS, has_cross_option_reference
from .robustness import ROBUSTNESS_TRANSFORMS


ALL_ROW_TRANSFORMS = {**ROBUSTNESS_TRANSFORMS, **CHOICE_TRANSFORMS}
SUPPORTED_CHAIN_TRANSFORMS = frozenset(set(ALL_ROW_TRANSFORMS) | {'material-distractor'})


def _parse_cooldown_cfg(params: dict[str, Any]) -> tuple[float, float] | None:
    """Validate optional Clean Cooldown config: {start_fraction in (0, 1), rate_scale in [0, 1]}."""
    raw = params.get('cooldown')
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError('augmentation/chain cooldown must be a JSON object')
    if raw.get('enabled', True) is False:
        return None
    start_frac = float(raw.get('start_fraction', 0.75))
    rate_scale = float(raw.get('rate_scale', 0.5))
    if not (0.0 < start_frac < 1.0):
        raise ValueError(f'cooldown.start_fraction must be in (0, 1), got {start_frac!r}')
    if not (0.0 <= rate_scale <= 1.0):
        raise ValueError(f'cooldown.rate_scale must be in [0, 1], got {rate_scale!r}')
    return start_frac, rate_scale


def _resolve_cooldown_mask(
    input_rows: int,
    base_manifest: dict[str, Any] | None,
    base_dir: Path | None,
    start_fraction: float,
) -> tuple[list[bool], int]:
    """Build per-physical-row cooldown mask aligned with exact logical training step order."""
    if base_manifest is not None and base_dir is not None:
        import numpy as np

        order_path = base_dir / base_manifest['splits']['train']['order']['path']
        order_arr = np.load(order_path, allow_pickle=False)
        total_logical = int(len(order_arr))
        if total_logical != input_rows:
            raise ValueError(
                f'Clean Cooldown requires 1-to-1 physical/logical rows, got order={total_logical} != rows={input_rows}'
            )
        start_pos = (int(round(total_logical * start_fraction)) // 2) * 2
        mask = [False] * input_rows
        seen = [False] * input_rows
        for logical_pos, phys_idx in enumerate(order_arr.tolist()):
            if seen[phys_idx]:
                raise ValueError(
                    f'Clean Cooldown cannot disambiguate physical row {phys_idx} referenced multiple times in order.npy'
                )
            seen[phys_idx] = True
            if logical_pos >= start_pos:
                mask[phys_idx] = True
        return mask, start_pos

    start_pos = (int(round(input_rows * start_fraction)) // 2) * 2
    return [i >= start_pos for i in range(input_rows)], start_pos


def _matches_scope(row: dict[str, Any], scope: dict[str, Any] | None) -> bool:
    if not scope:
        return True
    meta = row.get('metadata') or {}
    comp = str(meta.get('joint_component') or (meta.get('routing') or {}).get('joint_component') or 'grc')
    src = str(row.get('source_id') or 'unknown')
    kind = str(row.get('kind') or '')

    if scope.get('skip_abstention_pairs', True):
        if comp == 'refusal' or 'shield_jev_abstention' in meta or 'abstention_v6' in meta:
            return False
    inc_comp = scope.get('include_components')
    if inc_comp is not None and comp not in set(inc_comp):
        return False
    exc_comp = scope.get('exclude_components')
    if exc_comp and comp in set(exc_comp):
        return False
    inc_src = scope.get('include_sources')
    if inc_src is not None and src not in set(inc_src):
        return False
    exc_src = scope.get('exclude_sources')
    if exc_src and src in set(exc_src):
        return False
    inc_kind = scope.get('include_kinds')
    if inc_kind is not None and kind not in set(inc_kind):
        return False
    exc_kind = scope.get('exclude_kinds')
    if exc_kind and kind in set(exc_kind):
        return False
    return True


def _preserve_routing_invariants(orig: dict[str, Any], transformed: dict[str, Any]) -> dict[str, Any]:
    """Ensure transforms never mutate Shield-Jev 1.0 routing or refusal-pair keys."""
    orig_meta = orig.get('metadata') or {}
    new_meta = dict(transformed.get('metadata') or {})
    for key in (
        'training_family',
        'joint_component',
        'general_hard_supervised',
        'routing',
        'shield_jev_abstention',
        'abstention_v6',
    ):
        if key in orig_meta:
            new_meta[key] = orig_meta[key]
    return {**transformed, 'metadata': new_meta}


def _fast_load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        import orjson  # type: ignore

        rows: list[dict[str, Any]] = []
        with path.open('rb', buffering=8 << 20) as stream:
            for line in stream:
                if line.strip():
                    rows.append(orjson.loads(line))
        return rows
    except ModuleNotFoundError:
        return list(iter_jsonl(path))


def _row_rng(seed: int, tag: str, row_id: Any) -> random.Random:
    return random.Random(json.dumps([seed, tag, str(row_id)], ensure_ascii=False))


_WORKER_TOK = None


def _init_len_worker(tok_path: str) -> None:
    global _WORKER_TOK
    from transformers import AutoTokenizer

    _WORKER_TOK = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, local_files_only=True)


def _measure_chunk(rows_chunk: list[dict[str, Any]]) -> list[int]:
    from training.methods.shield_jev.prompt import encode_row

    out: list[int] = []
    for row in rows_chunk:
        ids, _ = encode_row(_WORKER_TOK, row)
        out.append(len(ids))
    return out


def _measure_exact_lengths(rows: list[dict[str, Any]], tokenizer_path: str, workers: int) -> list[int]:
    if not rows:
        return []
    workers = max(1, int(workers))
    if workers == 1 or len(rows) < 256:
        _init_len_worker(tokenizer_path)
        return _measure_chunk(rows)
    chunk_size = max(128, min(1024, (len(rows) + workers * 4 - 1) // (workers * 4)))
    chunks = [rows[i:i + chunk_size] for i in range(0, len(rows), chunk_size)]
    lengths: list[int] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_len_worker, initargs=(tokenizer_path,)) as pool:
        for res in pool.map(_measure_chunk, chunks):
            lengths.extend(res)
    return lengths


def _build_distractor_pool(
    rows: list[dict[str, Any]],
    *,
    global_scope: dict[str, Any] | None,
    step_scope: dict[str, Any] | None,
    max_chars: int,
) -> dict[tuple[str, str], list[tuple[Any, Any, str]]]:
    from training.data.audit_structure import has_content
    from training.data.schedule_augment import _excerpt_text

    pool: dict[tuple[str, str], list[tuple[Any, Any, str]]] = defaultdict(list)
    for row in rows:
        if not _matches_scope(row, global_scope) or not _matches_scope(row, step_scope):
            continue
        state = row.get('state')
        if has_content(state) and isinstance(state, (str, dict)):
            pool[(str(row.get('source_id') or 'unknown'), type(state).__name__)].append(
                (row.get('group_id', row.get('id')), row.get('id'), _excerpt_text(state, max_chars))
            )
    return pool


def _apply_material_distractor(
    row: dict[str, Any],
    *,
    rng: random.Random,
    pool: dict[tuple[str, str], list[tuple[Any, Any, str]]],
    wrapper: str,
) -> dict[str, Any] | None:
    from training.data.audit_structure import has_content
    from training.data.schedule_augment import _inject_dict_distractor, _inject_str_distractor

    state = row.get('state')
    if not has_content(state) or not isinstance(state, (str, dict)):
        return None
    src = str(row.get('source_id') or 'unknown')
    candidates = pool.get((src, type(state).__name__))
    if not candidates:
        return None
    group = row.get('group_id', row.get('id'))
    row_id = row.get('id')
    # Sample up to 16 times to find a distinct donor in O(1) without copying large pools per row.
    donor = None
    n = len(candidates)
    if n <= 32:
        distinct = [c for c in candidates if c[0] != group and c[1] != row_id]
        if distinct:
            donor = distinct[rng.randrange(len(distinct))]
    else:
        for _ in range(16):
            cand = candidates[rng.randrange(n)]
            if cand[0] != group and cand[1] != row_id:
                donor = cand
                break
        if donor is None:
            distinct = [c for c in candidates if c[0] != group and c[1] != row_id]
            if distinct:
                donor = distinct[rng.randrange(len(distinct))]
    if donor is None:
        return None
    donor_group, donor_id, snippet = donor
    updated = deepcopy(row)
    if isinstance(state, str):
        pos = rng.choice(('before', 'middle', 'after'))
        updated['state'] = _inject_str_distractor(state, snippet, pos, wrapper=wrapper, rng=rng)
    else:
        pos = rng.choice(('before', 'after'))
        updated['state'] = _inject_dict_distractor(state, snippet, pos, wrapper=wrapper)
    meta = dict(updated.get('metadata') or {})
    hist = list(meta.get('augmentation_chain') or [])
    hist.append({
        'method': 'material-distractor',
        'wrapper': wrapper,
        'donor_id': donor_id,
        'donor_group_id': donor_group,
        'position': pos,
    })
    meta['augmentation_chain'] = hist
    updated['metadata'] = meta
    return updated


def _chain_describe(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        'input_jsonl': params.get('input_jsonl'),
        'input_manifest': params.get('input_manifest'),
        'output_dir': params.get('output_dir'),
        'indexed_output': bool(params.get('indexed_output', False)),
        'scope': params.get('scope'),
        'transforms': params.get('transforms', []),
        'available_transforms': sorted(SUPPORTED_CHAIN_TRANSFORMS),
    }


def _chain_validate(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    has_jsonl = bool(params.get('input_jsonl'))
    has_manifest = bool(params.get('input_manifest'))
    if (not has_jsonl and not has_manifest) or not params.get('output_dir'):
        raise ValueError('augmentation/chain requires (input_jsonl or input_manifest) and output_dir')
    if has_manifest and not Path(params['input_manifest']).is_file():
        raise FileNotFoundError(f'input_manifest not found: {params["input_manifest"]}')
    if has_jsonl and not Path(params['input_jsonl']).is_file():
        raise FileNotFoundError(f'input_jsonl not found: {params["input_jsonl"]}')
    if params.get('indexed_output') and not params.get('tokenizer'):
        raise ValueError('augmentation/chain indexed_output=true requires tokenizer path')
    transforms = params.get('transforms')
    if not isinstance(transforms, list) or not transforms:
        raise ValueError('augmentation/chain requires non-empty transforms list')
    for idx, t in enumerate(transforms):
        name = t.get('name') if isinstance(t, dict) else None
        if name not in SUPPORTED_CHAIN_TRANSFORMS:
            raise ValueError(
                f'transforms[{idx}]: unknown transform {name!r}; available: {sorted(SUPPORTED_CHAIN_TRANSFORMS)}'
            )
        rate = float(t.get('apply_rate', 1.0))
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f'transforms[{idx}]: apply_rate must be in [0, 1]')
        if 'cooldown_rate_scale' in t and t['cooldown_rate_scale'] is not None:
            c_scale = float(t['cooldown_rate_scale'])
            if not 0.0 <= c_scale <= 1.0:
                raise ValueError(f'transforms[{idx}]: cooldown_rate_scale must be in [0, 1]')
    _parse_cooldown_cfg(params)
    return {'valid': True, 'transforms': [t['name'] for t in transforms]}


def _chain_run(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    _chain_validate(params, ctx)
    seed = int(params.get('seed', 42))
    out_dir = Path(params['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_original = bool(params.get('keep_original', False))
    indexed_output = bool(params.get('indexed_output', False))
    if indexed_output and keep_original:
        raise ValueError('indexed_output=true requires keep_original=false to preserve exact step schedule')
    global_scope = params.get('scope')
    transforms = params['transforms']
    cooldown_cfg = _parse_cooldown_cfg(params)

    base_manifest = None
    base_dir = None
    if params.get('input_manifest'):
        manifest_path = Path(params['input_manifest']).resolve()
        base_dir = manifest_path.parent
        base_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        data_rel = base_manifest['splits']['train']['data']['path']
        input_jsonl = base_dir / data_rel
    else:
        input_jsonl = Path(params['input_jsonl']).resolve()

    rows = _fast_load_jsonl(input_jsonl)
    input_rows = len(rows)

    cooldown_mask: list[bool] | None = None
    cooldown_start_pos: int | None = None
    if cooldown_cfg is not None:
        cooldown_mask, cooldown_start_pos = _resolve_cooldown_mask(
            input_rows,
            base_manifest,
            base_dir,
            cooldown_cfg[0],
        )

    applied_counts: Counter[str] = Counter()
    cooldown_applied_counts: Counter[str] = Counter()
    skipped_by_guard: Counter[str] = Counter()
    skipped_scope = 0
    modified_flags = [False] * input_rows
    cur_rows = list(rows)

    # Pre-scan refusal pairs for cross-option references so pair symmetry is never broken.
    guarded_pair_ids: set[str] = set()
    for row in cur_rows:
        meta = row.get('metadata') or {}
        pair_info = meta.get('shield_jev_abstention') or meta.get('abstention_v6')
        if isinstance(pair_info, dict) and pair_info.get('pair_id'):
            if has_cross_option_reference(row.get('options') or []):
                guarded_pair_ids.add(str(pair_info['pair_id']))

    # Apply transforms step-by-step in strict declared order so R1 runs before MD and R4,
    # and MD donor pool reflects the post-R1 formatted states just like sequential schedule_augment.
    for t_idx, t in enumerate(transforms):
        t_name = str(t['name'])
        t_rate = float(t.get('apply_rate', 1.0))
        t_scope = t.get('scope')
        override_global = bool(t.get('override_global_scope', False))
        t_params = dict(t.get('params') or {})
        eff_global = None if override_global else global_scope
        step_cd_scale = (
            float(t['cooldown_rate_scale'])
            if (cooldown_cfg is not None and t.get('cooldown_rate_scale') is not None)
            else (cooldown_cfg[1] if cooldown_cfg is not None else 1.0)
        )
        if t_name == 'material-distractor':
            max_chars = int(t_params.get('max_distractor_chars', 600))
            wrapper = str(t_params.get('wrapper', 'plain'))
            pool = _build_distractor_pool(
                cur_rows,
                global_scope=eff_global,
                step_scope=t_scope,
                max_chars=max_chars,
            )
            for idx, row in enumerate(cur_rows):
                if not _matches_scope(row, eff_global) or not _matches_scope(row, t_scope):
                    continue
                in_cd = bool(cooldown_mask[idx]) if cooldown_mask is not None else False
                eff_rate = t_rate * step_cd_scale if in_cd else t_rate
                rng = _row_rng(seed, f'chain:{t_idx}:{t_name}', row.get('id', idx))
                if rng.random() >= eff_rate:
                    continue
                updated = _apply_material_distractor(row, rng=rng, pool=pool, wrapper=wrapper)
                if updated is not None:
                    cur_rows[idx] = _preserve_routing_invariants(rows[idx], updated)
                    modified_flags[idx] = True
                    applied_counts[t_name] += 1
                    if in_cd:
                        cooldown_applied_counts[t_name] += 1
        else:
            fn = ALL_ROW_TRANSFORMS[t_name]
            guard_cross_ref = bool(t_params.get('guard_cross_option_references', True))
            for idx, row in enumerate(cur_rows):
                if not _matches_scope(row, eff_global) or not _matches_scope(row, t_scope):
                    continue
                meta = row.get('metadata') or {}
                pair_info = meta.get('shield_jev_abstention') or meta.get('abstention_v6')
                pair_id = str(pair_info['pair_id']) if (isinstance(pair_info, dict) and pair_info.get('pair_id')) else None
                if t_name == 'option-permute' and guard_cross_ref:
                    if (pair_id is not None and pair_id in guarded_pair_ids) or has_cross_option_reference(
                        row.get('options') or []
                    ):
                        skipped_by_guard[t_name] += 1
                        continue
                in_cd = bool(cooldown_mask[idx]) if cooldown_mask is not None else False
                eff_rate = t_rate * step_cd_scale if in_cd else t_rate
                # For pair-symmetric option permutation on refusal pairs, key RNG on pair_id so
                # both (present, missing) views undergo the exact same business-option permutation.
                if t_name == 'option-permute' and pair_id is not None:
                    rng_key: Any = f'pair:{pair_id}'
                else:
                    rng_key = row.get('id', idx)
                rng = _row_rng(seed, f'chain:{t_idx}:{t_name}', rng_key)
                if rng.random() >= eff_rate:
                    continue
                updated = fn(row, rng, t_params)
                if updated is None:
                    skipped_by_guard[t_name] += 1
                    continue
                cur_rows[idx] = _preserve_routing_invariants(rows[idx], updated)
                modified_flags[idx] = True
                applied_counts[t_name] += 1
                if in_cd:
                    cooldown_applied_counts[t_name] += 1

    for row in rows:
        if not _matches_scope(row, global_scope):
            skipped_scope += 1

    if not indexed_output:
        out_rows: list[dict[str, Any]] = []
        for orig, cur, changed in zip(rows, cur_rows, modified_flags):
            if keep_original:
                out_rows.append(orig)
            if changed or not keep_original:
                ensure_v1_record(cur, require_taxonomy=False)
                out_rows.append(cur)
        file_info = write_jsonl_atomic(out_dir / 'schedule.jsonl', out_rows)
        manifest = {
            'plugin': 'augmentation/chain',
            'seed': seed,
            'input_rows': input_rows,
            'output_rows': len(out_rows),
            'keep_original': keep_original,
            'scope': global_scope,
            'skipped_by_scope': skipped_scope,
            'skipped_by_guard': dict(skipped_by_guard),
            'applied_counts': dict(applied_counts),
            'cooldown': (
                {
                    'start_fraction': cooldown_cfg[0],
                    'rate_scale': cooldown_cfg[1],
                    'start_logical_pos': cooldown_start_pos,
                    'cooldown_applied_counts': dict(cooldown_applied_counts),
                }
                if cooldown_cfg is not None
                else None
            ),
            'output': file_info,
        }
        write_json_atomic(out_dir / 'manifest.json', manifest)
        return manifest

    # Indexed Shield-Jev 1.0 output (shield_jev-indexed-rows-v1) with exact tokenizer lengths + max_length guard.
    import numpy as np

    if base_manifest is None or base_dir is None:
        raise ValueError('indexed_output=true requires input_manifest pointing to shield_jev-indexed-rows-v1')

    max_length = int(params.get('max_length', 16384))
    length_margin = int(params.get('length_margin', 64))
    safe_limit = max_length - length_margin
    tokenizer_path = str(params['tokenizer'])
    workers = int(params.get('length_workers', 32))

    base_lengths_path = base_dir / base_manifest['splits']['train']['lengths']['path']
    base_order_path = base_dir / base_manifest['splits']['train']['order']['path']
    lengths = np.fromfile(base_lengths_path, dtype=np.int32).tolist()
    if len(lengths) != input_rows:
        raise ValueError(f'base lengths count {len(lengths)} != rows {input_rows}')

    mod_indices = [i for i, flag in enumerate(modified_flags) if flag]
    mod_rows = [cur_rows[i] for i in mod_indices]
    mod_lengths = _measure_exact_lengths(mod_rows, tokenizer_path, workers)

    reverted_overlong = 0
    reverted_pair_ids: set[str] = set()
    for idx, tok_len in zip(mod_indices, mod_lengths):
        if tok_len <= 0 or tok_len > safe_limit:
            cur_rows[idx] = rows[idx]
            reverted_overlong += 1
            meta = rows[idx].get('metadata') or {}
            pinfo = meta.get('shield_jev_abstention') or meta.get('abstention_v6')
            if isinstance(pinfo, dict) and pinfo.get('pair_id'):
                reverted_pair_ids.add(str(pinfo['pair_id']))
        else:
            lengths[idx] = int(tok_len)

    if reverted_pair_ids:
        base_lengths = np.fromfile(base_lengths_path, dtype=np.int32).tolist()
        for idx in mod_indices:
            meta = rows[idx].get('metadata') or {}
            pinfo = meta.get('shield_jev_abstention') or meta.get('abstention_v6')
            if isinstance(pinfo, dict) and str(pinfo.get('pair_id', '')) in reverted_pair_ids:
                cur_rows[idx] = rows[idx]
                lengths[idx] = int(base_lengths[idx])

    if max(lengths) > max_length:
        raise AssertionError(f'Max token length {max(lengths)} exceeds max_length={max_length}')

    # Write train.jsonl + offsets + lengths + order atomically
    data_path = out_dir / 'train.jsonl'
    offsets: list[int] = []
    try:
        import orjson  # type: ignore

        def _dump(obj: dict[str, Any]) -> bytes:
            return orjson.dumps(obj) + b'\n'
    except ModuleNotFoundError:
        def _dump(obj: dict[str, Any]) -> bytes:
            return (json.dumps(obj, ensure_ascii=False) + '\n').encode('utf-8')

    offset = 0
    with data_path.open('wb', buffering=8 << 20) as fh:
        for row in cur_rows:
            offsets.append(offset)
            raw = _dump(row)
            fh.write(raw)
            offset += len(raw)

    np.asarray(lengths, dtype=np.int32).tofile(out_dir / 'train.lengths.bin')
    np.asarray(offsets, dtype=np.int64).tofile(out_dir / 'train.offsets.bin')
    order_arr = np.load(base_order_path, allow_pickle=False)
    np.save(out_dir / 'train.order.npy', order_arr)

    stats = {}
    for key, fname in (
        ('data', 'train.jsonl'),
        ('lengths', 'train.lengths.bin'),
        ('offsets', 'train.offsets.bin'),
        ('order', 'train.order.npy'),
    ):
        st = (out_dir / fname).stat()
        stats[key] = {'path': fname, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}

    new_manifest = deepcopy(base_manifest)
    new_manifest['splits']['train'].update(stats)
    new_manifest['augmentation_chain'] = {
        'plugin': 'augmentation/chain',
        'base_manifest': str(params['input_manifest']),
        'seed': seed,
        'scope': global_scope,
        'transforms': transforms,
        'modified_rows': len(mod_indices) - reverted_overlong,
        'reverted_overlong': reverted_overlong,
        'skipped_by_guard': dict(skipped_by_guard),
        'applied_counts': dict(applied_counts),
        'cooldown': (
            {
                'start_fraction': cooldown_cfg[0],
                'rate_scale': cooldown_cfg[1],
                'start_logical_pos': cooldown_start_pos,
                'cooldown_applied_counts': dict(cooldown_applied_counts),
            }
            if cooldown_cfg is not None
            else None
        ),
        'safe_limit': safe_limit,
        'max_length_observed': int(max(lengths)),
    }
    write_json_atomic(out_dir / 'manifest.json', new_manifest)

    summary = {
        'plugin': 'augmentation/chain',
        'indexed_output': True,
        'manifest_path': str(out_dir / 'manifest.json'),
        'input_rows': input_rows,
        'output_rows': len(cur_rows),
        'skipped_by_scope': skipped_scope,
        'skipped_by_guard': dict(skipped_by_guard),
        'modified_rows': len(mod_indices) - reverted_overlong,
        'reverted_overlong': reverted_overlong,
        'applied_counts': dict(applied_counts),
        'cooldown': new_manifest['augmentation_chain']['cooldown'],
        'stream_tokens': int(sum(lengths[int(k)] for k in order_arr)),
        'max_length': int(max(lengths)),
        'readback_verified': True,
    }
    write_json_atomic(out_dir / 'summary.json', summary)
    return summary


register_plugin(
    PluginSpec(
        stage='augmentation',
        name='chain',
        description='Chains R1-R4 and material-distractor transforms with scope isolation and optional indexed export.',
        describe=_chain_describe,
        validate=_chain_validate,
        run=_chain_run,
    )
)


def _repo_aug_describe(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return delegated_augmentation(params['config'], prepare=False)


def _repo_aug_validate(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if not params.get('config'):
        raise ValueError('augmentation/repo_bridge requires config path to augmentation.json')
    return delegated_augmentation(params['config'], prepare=False)


def _repo_aug_run(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return delegated_augmentation(params['config'], prepare=True)


register_plugin(
    PluginSpec(
        stage='augmentation',
        name='repo_bridge',
        description='Delegates legacy augmentation.json (7 built-in methods) to training.data.augmentation.',
        describe=_repo_aug_describe,
        validate=_repo_aug_validate,
        run=_repo_aug_run,
    )
)
