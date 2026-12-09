"""Step-exact 4-slot Shield-Jev 1.0 mixer producing shield_jev-indexed-rows-v1 streams.

Supports the merged arm10-aligned 6-subslot layout:
  1A. general_anchor (Type-G2): training_family=general, joint_component=general, general_hard_supervised=False
  1B. general_specialist (Type-G1): training_family=general, joint_component=general, general_hard_supervised=True
  2A. grc_main: training_family=grc, joint_component=grc (supports direct JSONL and training-manifest.json)
  2B. grc_backfill: training_family=grc, joint_component=bridge_grc
  3.  multi_choice: training_family=grc, joint_component=multi (default excludes MOOCCubeX)
  4.  refusal_pairs: training_family=grc, joint_component=refusal (atomic (present, missing) pairs in even slots)
"""


from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import shutil
import struct
from typing import Any

import numpy as np

from ...io_utils import iter_jsonl, write_json_atomic
from ...registry import PluginSpec, register_plugin
from ...schemas.records import (
    GENERAL_HARD_THRESHOLD_DEFAULT,
    REFUSAL_OPTION_LABEL,
    ensure_v1_record,
    validate_shield_jev_routing,
)
EXCLUDED_SOURCES_DEFAULT = frozenset({'GLEIF'})


def waterfill(capacities: dict[str, int], budget: int) -> dict[str, int]:
    """Allocate integer budget across buckets without letting giant sources drown small ones."""
    if budget <= 0 or not capacities:
        return {k: 0 for k in capacities}
    total_cap = sum(max(0, v) for v in capacities.values())
    if total_cap <= budget:
        return {k: max(0, v) for k, v in capacities.items()}

    alloc = {k: 0 for k in capacities}
    remaining_keys = sorted(k for k, v in capacities.items() if v > 0)
    rem_budget = budget

    while remaining_keys and rem_budget > 0:
        share = rem_budget // len(remaining_keys)
        if share == 0:
            for k in remaining_keys[:rem_budget]:
                alloc[k] += 1
            rem_budget = 0
            break
        next_keys: list[str] = []
        used = 0
        for k in remaining_keys:
            cap_left = capacities[k] - alloc[k]
            take = min(cap_left, share)
            alloc[k] += take
            used += take
            if alloc[k] < capacities[k]:
                next_keys.append(k)
        rem_budget -= used
        if used == 0:
            break
        remaining_keys = next_keys
    return alloc


def _load_merged_annotations(paths: list[str | Path]) -> dict[tuple[str, str], dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for p in paths:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f'Annotation file not found: {path}')
        for ann in iter_jsonl(path):
            key = (str(ann.get('source_id', 'unknown')), str(ann.get('id', '')))
            prev = merged.get(key)
            if prev is None:
                merged[key] = dict(ann)
            else:
                leaked = bool(prev.get('q2_leak_exact')) or bool(ann.get('q2_leak_exact'))
                admitted = (not leaked) and bool(prev.get('admitted', True)) and bool(ann.get('admitted', True))
                quad = ann.get('quadrant') if ann.get('q4_judge_model') else prev.get('quadrant', 'Q1_clean_clean')
                if leaked:
                    quad = 'Q3_dirty_or_ambiguous_label'
                prev.update({k: v for k, v in ann.items() if v is not None})
                prev['q2_leak_exact'] = leaked
                prev['admitted'] = admitted
                prev['quadrant'] = quad
    return merged

INDEXED_SCHEMA = 'shield_jev-indexed-rows-v1'
DEFAULT_MC_EXCLUDE = frozenset({'MOOCCubeX'})

DEFAULT_T2_MATCHING_SOURCES = frozenset({
    't2ranking',
    'chip_cdn',
    'memory_relevance',
    'cmedqa2',
})


def _is_t2_matching_row(row: dict[str, Any], extra_t2_sources: set[str]) -> bool:
    src = str(row.get('source_id') or '')
    if src in DEFAULT_T2_MATCHING_SOURCES or src in extra_t2_sources:
        return True
    meta = row.get('metadata') or {}
    task_15 = str((meta.get('taxonomy') or {}).get('task_15') or '')
    gen_task = str(meta.get('general_task') or '')
    return task_15.startswith('2.') or gen_task in ('T2', '2. 匹配与对齐')


def _apply_t2_cap(
    rows: list[dict[str, Any]],
    quota: int,
    *,
    max_t2_share: float | None,
    extra_t2_sources: set[str],
    rng: random.Random,
    rejected: Counter[str],
) -> list[dict[str, Any]]:
    if max_t2_share is None or not rows:
        return rows
    t2_cap = max(0, int(quota * float(max_t2_share)))
    t2_rows = [r for r in rows if _is_t2_matching_row(r, extra_t2_sources)]
    other_rows = [r for r in rows if not _is_t2_matching_row(r, extra_t2_sources)]
    if len(t2_rows) <= t2_cap:
        return rows
    rng.shuffle(t2_rows)
    dropped = len(t2_rows) - t2_cap
    rejected['anchor_t2_matching_capped'] += dropped
    return other_rows + t2_rows[:t2_cap]


_WORKER_TOKENIZER = None


def _dumps_line(row: dict[str, Any]) -> bytes:
    try:
        import orjson  # type: ignore

        return orjson.dumps(row) + b'\n'
    except ModuleNotFoundError:
        return (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode('utf-8')


def _init_tokenizer_worker(model_path: str) -> None:
    global _WORKER_TOKENIZER
    from transformers import AutoTokenizer

    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def _encode_length_chunk(raw_lines: list[bytes]) -> list[int]:
    from training.methods.shield_jev.prompt import encode_row

    out: list[int] = []
    for raw in raw_lines:
        row = json.loads(raw)
        tokens, _ = encode_row(_WORKER_TOKENIZER, row)
        out.append(len(tokens))
    return out


def _approx_token_length(row: dict[str, Any]) -> int:
    state = row.get('state')
    s_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True)
    q_text = str(row.get('question', ''))
    o_text = ' '.join(str(o) for o in (row.get('options') or []))
    total_chars = len(s_text) + len(q_text) + len(o_text)
    return max(16, (total_chars + 2) // 3)


def _compute_lengths(
    rows: list[dict[str, Any]],
    *,
    length_mode: str,
    tokenizer_path: str | None,
    workers: int,
) -> tuple[list[bytes], list[int]]:
    raw_lines = [_dumps_line(r) for r in rows]
    if not raw_lines:
        return [], []
    if length_mode == 'approx':
        return raw_lines, [_approx_token_length(r) for r in rows]
    if not tokenizer_path:
        raise ValueError('length_mode="tokenizer" requires a valid tokenizer path')
    chunk_size = 2000
    chunks = [raw_lines[i : i + chunk_size] for i in range(0, len(raw_lines), chunk_size)]
    lengths: list[int] = []
    if workers <= 1 or len(chunks) == 1:
        _init_tokenizer_worker(tokenizer_path)
        for chunk in chunks:
            lengths.extend(_encode_length_chunk(chunk))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_tokenizer_worker,
            initargs=(tokenizer_path,),
        ) as pool:
            for part in pool.map(_encode_length_chunk, chunks):
                lengths.extend(part)
    if len(lengths) != len(raw_lines):
        raise RuntimeError(f'Length computation mismatch: {len(lengths)} != {len(raw_lines)}')
    return raw_lines, lengths


def _row_supervision_label(row: dict[str, Any]) -> str:
    comp = (row.get('metadata') or {}).get('joint_component', '')
    if row.get('kind') == 'multi-choice' or comp == 'multi':
        return 'multi'
    opts = row.get('options') or []
    tgt = row.get('target') or []
    if REFUSAL_OPTION_LABEL in opts:
        idx = opts.index(REFUSAL_OPTION_LABEL)
        return 'missing' if (idx < len(tgt) and float(tgt[idx]) >= 0.5) else 'present'
    return 'ordinary'


def _get_nested(row: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = row
    for part in dotted_key.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _matches_record_filter(row: dict[str, Any], record_filter: dict[str, Any] | None) -> bool:
    if not record_filter:
        return True
    for k, expected in record_filter.items():
        val = _get_nested(row, k) if '.' in k else row.get(k)
        if val != expected:
            return False
    return True


def _iter_pool_entries(pools: list[Any], *, exclude_sources: set[str]) -> list[tuple[Path, dict[str, Any] | None, dict[str, Any]]]:
    """Expand direct JSONL entries and training-manifest.json descriptors into (path, record_filter, extra)."""
    resolved: list[tuple[Path, dict[str, Any] | None, dict[str, Any]]] = []
    for entry in pools or []:
        if isinstance(entry, str):
            resolved.append((Path(entry), None, {}))
            continue
        if not isinstance(entry, dict):
            raise ValueError(f'Invalid pool entry: {entry!r}')
        if entry.get('enabled', True) is False:
            continue
        if entry.get('manifest_json'):
            m_path = Path(entry['manifest_json'])
            manifest = json.loads(m_path.read_text(encoding='utf-8'))
            for src_item in manifest.get('sources') or []:
                ds = str(src_item.get('dataset') or '')
                if ds in exclude_sources:
                    continue
                resolved.append((
                    Path(src_item['path']),
                    src_item.get('record_filter'),
                    {'default_domain': src_item.get('domain'), 'default_source_id': ds},
                ))
        elif entry.get('path'):
            resolved.append((
                Path(entry['path']),
                entry.get('record_filter'),
                {k: v for k, v in entry.items() if k not in ('path', 'record_filter', 'enabled')},
            ))
        else:
            raise ValueError(f'Pool entry requires "path" or "manifest_json": {entry!r}')
    return resolved


def _fast_iter_jsonl(path: Path):
    """Stream JSONL using orjson when installed for 5-10x faster multi-GB scanning."""
    try:
        import orjson  # type: ignore

        with path.open('rb', buffering=8 << 20) as stream:
            for line in stream:
                if not line.strip():
                    continue
                yield orjson.loads(line)
    except ModuleNotFoundError:
        yield from iter_jsonl(path)


def _reservoir_sample_stream(stream_iter, k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Exact uniform reservoir sampling without replacement in O(k) memory."""
    if k <= 0:
        return []
    res: list[dict[str, Any]] = []
    for i, item in enumerate(stream_iter):
        if i < k:
            res.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                res[j] = item
    return res


def _compute_two_level_alloc(
    domain_src_supply: dict[str, dict[str, int]],
    total_quota: int,
    *,
    domain_min_share: float = 0.0,
    domain_balance_alpha: float = 0.0,
    small_source_max_repeat: int = 1,
    small_source_repeat_below: int = 1500,
) -> tuple[dict[str, int], dict[str, int]]:
    """Two-level quota allocation: domain-level floor/waterfill, then within-domain source waterfill.

    Returns (domain_quotas, source_quotas). Small sources (< small_source_repeat_below) may receive up to
    small_source_max_repeat full epochs so tiny domains (e.g. CYBER) are not starved or forgotten.
    """
    eff_by_dom: dict[str, dict[str, int]] = {}
    dom_cap: dict[str, int] = {}
    for dom, srcs in domain_src_supply.items():
        eff_srcs: dict[str, int] = {}
        for src, n in srcs.items():
            if n <= 0:
                continue
            rep = max(1, int(small_source_max_repeat)) if n < int(small_source_repeat_below) else 1
            eff_srcs[src] = n * rep
        if eff_srcs:
            eff_by_dom[dom] = eff_srcs
            dom_cap[dom] = sum(eff_srcs.values())

    if not dom_cap:
        raise ValueError('No nonempty domains available for two-level allocation')
    total_supply = sum(dom_cap.values())
    if total_supply < total_quota:
        raise ValueError(f'Two-level effective supply {total_supply} < quota {total_quota}')

    # Level 1: domain quotas
    dom_quotas: dict[str, int] = {d: 0 for d in dom_cap}
    if domain_min_share > 0.0:
        floor_target = int(round(total_quota * float(domain_min_share)))
        for d in sorted(dom_cap):
            dom_quotas[d] = min(dom_cap[d], floor_target)
    remaining = total_quota - sum(dom_quotas.values())
    if remaining < 0:
        # Scale floors proportionally if min_share * num_domains > 1.0
        dom_quotas = waterfill(dom_cap, total_quota)
        remaining = 0
    if remaining > 0:
        rem_caps = {d: dom_cap[d] - dom_quotas[d] for d in dom_cap if dom_cap[d] > dom_quotas[d]}
        if float(domain_balance_alpha) <= 0.0:
            extra = waterfill(rem_caps, remaining)
            for d, v in extra.items():
                dom_quotas[d] += v
        else:
            # Power-smoothed allocation w_d ∝ dom_cap[d]^alpha with iterative capping
            active = dict(rem_caps)
            left = remaining
            while left > 0 and active:
                weights = {d: (dom_cap[d] ** float(domain_balance_alpha)) for d in active}
                w_sum = sum(weights.values())
                proposed = {d: int(math.floor(left * weights[d] / w_sum)) for d in active}
                # Distribute rounding remainder by largest fractional part
                rem_r = left - sum(proposed.values())
                fracs = sorted(active, key=lambda d: (left * weights[d] / w_sum) - proposed[d], reverse=True)
                for d in fracs[:rem_r]:
                    proposed[d] += 1
                saturated = False
                for d, add in list(proposed.items()):
                    if add >= active[d]:
                        dom_quotas[d] += active[d]
                        left -= active[d]
                        del active[d]
                        saturated = True
                if not saturated:
                    for d, add in proposed.items():
                        dom_quotas[d] += add
                    left = 0

    # Level 2: within-domain source waterfill
    src_quotas: dict[str, int] = {}
    for d in sorted(eff_by_dom):
        dq = dom_quotas.get(d, 0)
        if dq <= 0:
            continue
        alloc_s = waterfill(eff_by_dom[d], dq)
        for src, take in alloc_s.items():
            src_quotas[src] = src_quotas.get(src, 0) + take
    return dom_quotas, src_quotas


def _pick_domain_balanced_rows(
    rows: list[dict[str, Any]],
    quota: int,
    *,
    rng: random.Random,
    domain_min_share: float = 0.03,
    domain_balance_alpha: float = 0.0,
    small_source_max_repeat: int = 3,
    small_source_repeat_below: int = 1500,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_dom_src: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        dom = str(r.get('domain') or (r.get('metadata') or {}).get('taxonomy', {}).get('domain') or 'UNKNOWN')
        src = str(r.get('source_id', 'unknown'))
        by_dom_src[dom][src].append(r)

    supply = {dom: {src: len(b) for src, b in srcs.items()} for dom, srcs in by_dom_src.items()}
    dom_quotas, src_quotas = _compute_two_level_alloc(
        supply,
        quota,
        domain_min_share=domain_min_share,
        domain_balance_alpha=domain_balance_alpha,
        small_source_max_repeat=small_source_max_repeat,
        small_source_repeat_below=small_source_repeat_below,
    )

    chosen: list[dict[str, Any]] = []
    for dom in sorted(by_dom_src):
        for src in sorted(by_dom_src[dom]):
            take = src_quotas.get(src, 0)
            if take <= 0:
                continue
            bucket = list(by_dom_src[dom][src])
            n = len(bucket)
            if take <= n:
                rng.shuffle(bucket)
                chosen.extend(bucket[:take])
            else:
                # Cycle full shuffled epochs and tag repeat copies with distinct id suffix so
                # downstream augmentation & deterministic BAT subsampling treat each epoch independently.
                ep = 0
                rem = take
                while rem > 0:
                    ep_bucket = list(bucket)
                    rng.shuffle(ep_bucket)
                    chunk = ep_bucket[: min(rem, n)]
                    if ep == 0:
                        chosen.extend(chunk)
                    else:
                        for item in chunk:
                            meta = dict(item.get('metadata') or {})
                            meta['epoch_repeat'] = ep
                            chosen.append({**item, 'id': f"{item['id']}__rep{ep}", 'metadata': meta})
                    rem -= len(chunk)
                    ep += 1

    if len(chosen) != quota:
        raise ValueError(f'Domain-balanced sampling produced {len(chosen)} != {quota}')
    return chosen, dom_quotas


def _load_slot_rows(
    pools: list[Any],
    *,
    ann_map: dict[tuple[str, str], dict[str, Any]],
    exclude_sources: set[str],
    rejected: Counter[str],
    modality_filter: str | None,
    manifest_target_budget: int | None = None,
    manifest_domain_balance: dict[str, Any] | None = None,
    manifest_source_tiers: list[dict[str, Any]] | None = None,
    exclude_kinds: set[str] | None = None,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sample_rng = rng or random.Random(42)

    # Pre-compute per-source streaming caps when manifest_json supplies exact train_rows,
    # avoiding loading tens of GB (e.g. 23GB AIMS.au) into RAM just to sample a few thousand rows.
    source_stream_caps: dict[str, int] = {}
    if manifest_target_budget is not None and manifest_target_budget > 0:
        manifest_caps: dict[str, int] = {}
        manifest_dom_caps: dict[str, dict[str, int]] = defaultdict(dict)
        for entry in pools or []:
            if isinstance(entry, dict) and entry.get('enabled', True) is not False and entry.get('manifest_json'):
                manifest = json.loads(Path(entry['manifest_json']).read_text(encoding='utf-8'))
                for src_item in manifest.get('sources') or []:
                    ds = str(src_item.get('dataset') or '')
                    if ds and ds not in exclude_sources:
                        tr = int(src_item.get('train_rows') or 0)
                        if tr > 0:
                            manifest_caps[ds] = tr
                            dom = str(src_item.get('domain') or 'UNKNOWN')
                            manifest_dom_caps[dom][ds] = tr
        if manifest_caps:
            if manifest_source_tiers:
                assigned_srcs: set[str] = set()
                for tier in manifest_source_tiers:
                    if not tier.get('rest'):
                        assigned_srcs.update(str(s) for s in (tier.get('sources') or []))
                raw_src_q: dict[str, int] = {}
                for tier in manifest_source_tiers:
                    tq = int(tier.get('quota', 0))
                    if tq <= 0:
                        continue
                    t_set = (
                        {s for s in manifest_caps if s not in assigned_srcs}
                        if tier.get('rest')
                        else ({str(s) for s in (tier.get('sources') or [])} & set(manifest_caps))
                    )
                    if not t_set:
                        continue
                    if tier.get('domain_balanced'):
                        t_dom_caps = {
                            dom: {s: n for s, n in srcs.items() if s in t_set}
                            for dom, srcs in manifest_dom_caps.items()
                        }
                        t_dom_caps = {dom: srcs for dom, srcs in t_dom_caps.items() if srcs}
                        _, t_alloc = _compute_two_level_alloc(
                            t_dom_caps,
                            tq,
                            domain_min_share=float(tier.get('domain_min_share', 0.03)),
                            domain_balance_alpha=float(tier.get('domain_balance_alpha', 0.0)),
                            small_source_max_repeat=int(tier.get('small_source_max_repeat', 3)),
                            small_source_repeat_below=int(tier.get('small_source_repeat_below', 1500)),
                        )
                    else:
                        t_caps = {s: manifest_caps[s] for s in t_set}
                        t_alloc = waterfill(t_caps, min(sum(t_caps.values()), tq))
                    for ds, qv in t_alloc.items():
                        raw_src_q[ds] = raw_src_q.get(ds, 0) + qv
                source_stream_caps = {
                    ds: min(manifest_caps[ds], int(math.ceil(raw_src_q.get(ds, 0) * 2.50)) + 256)
                    for ds in manifest_caps
                }
            elif manifest_domain_balance:
                _, raw_src_q = _compute_two_level_alloc(
                    manifest_dom_caps,
                    manifest_target_budget,
                    domain_min_share=float(manifest_domain_balance.get('domain_min_share', 0.03)),
                    domain_balance_alpha=float(manifest_domain_balance.get('domain_balance_alpha', 0.0)),
                    small_source_max_repeat=int(manifest_domain_balance.get('small_source_max_repeat', 3)),
                    small_source_repeat_below=int(manifest_domain_balance.get('small_source_repeat_below', 1500)),
                )
                source_stream_caps = {
                    ds: min(manifest_caps[ds], int(math.ceil(raw_src_q.get(ds, 0) * 1.25)) + 64)
                    for ds in manifest_caps
                }
            else:
                # Allocate with 1.15x headroom so overlong/leak filtering still meets exact quota cleanly.
                buffered = min(sum(manifest_caps.values()), int(math.ceil(manifest_target_budget * 1.15)))
                source_stream_caps = waterfill(manifest_caps, buffered)

    # Group pool entries by file path so shared files (like arm10 or shared GRC train.jsonl) are read once.
    by_path: dict[Path, list[tuple[dict[str, Any] | None, dict[str, Any]]]] = defaultdict(list)
    for path, rfilter, extra in _iter_pool_entries(pools, exclude_sources=exclude_sources):
        by_path[path].append((rfilter, extra))

    for path, specs in by_path.items():
        has_unfiltered = any(rf is None for rf, _ in specs)
        per_src_reservoirs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        per_src_seen: Counter[str] = Counter()
        per_spec_quota_reservoirs: dict[int, list[dict[str, Any]]] = defaultdict(list)
        per_spec_seen: Counter[int] = Counter()

        for row in _fast_iter_jsonl(path):
            matched_idx: int | None = None
            matched_extra: dict[str, Any] | None = None
            if has_unfiltered:
                matched_idx = 0
                matched_extra = specs[0][1]
            else:
                for s_idx, (rf, extra) in enumerate(specs):
                    if _matches_record_filter(row, rf):
                        matched_idx = s_idx
                        matched_extra = extra
                        break
            if matched_extra is None or matched_idx is None:
                continue
            if exclude_kinds and row.get('kind') in exclude_kinds:
                continue
            src = str(row.get('source_id') or matched_extra.get('default_source_id') or 'unknown')
            if src in exclude_sources:
                rejected['excluded_source'] += 1
                continue
            key = (src, str(row.get('id', '')))
            ann = ann_map.get(key)
            if ann is not None:
                if ann.get('q2_leak_exact'):
                    rejected['q2_leak'] += 1
                    continue
                if not ann.get('admitted', True):
                    rejected[f'not_admitted_{ann.get("quadrant", "unknown")}'] += 1
                    continue
            meta = dict(row.get('metadata') or {})
            tax = meta.get('taxonomy') or {}
            if modality_filter and tax.get('modality', 'text') != modality_filter:
                rejected['modality_filtered'] += 1
                continue
            if matched_extra.get('default_domain') and not row.get('domain'):
                row = {**row, 'domain': matched_extra['default_domain']}
            if not row.get('source_id'):
                row = {**row, 'source_id': src}
            if ann is not None:
                for gp_key in ('gold_prob', 'model_gold_prob', 'difficulty_gold_prob', 'qwen35_0.8b_gold_prob'):
                    if ann.get(gp_key) is not None:
                        meta['gold_prob'] = float(ann[gp_key])
                        row = {**row, 'metadata': meta}
                        break

            entry_quota = matched_extra.get('quota')
            if entry_quota is not None:
                cap = int(entry_quota)
                seen_i = per_spec_seen[matched_idx]
                per_spec_seen[matched_idx] = seen_i + 1
                buf = per_spec_quota_reservoirs[matched_idx]
                if seen_i < cap:
                    buf.append(row)
                else:
                    j = sample_rng.randint(0, seen_i)
                    if j < cap:
                        buf[j] = row
            elif src in source_stream_caps:
                cap = source_stream_caps[src]
                seen_i = per_src_seen[src]
                per_src_seen[src] = seen_i + 1
                buf = per_src_reservoirs[src]
                if seen_i < cap:
                    buf.append(row)
                else:
                    j = sample_rng.randint(0, seen_i)
                    if j < cap:
                        buf[j] = row
            else:
                rows.append(row)

        for buf in per_spec_quota_reservoirs.values():
            rows.extend(buf)
        for buf in per_src_reservoirs.values():
            rows.extend(buf)
    return rows


def _stamp_routing(
    row: dict[str, Any],
    *,
    training_family: str,
    joint_component: str,
    general_hard_supervised: bool,
    hard_threshold: float,
) -> dict[str, Any]:
    meta = dict(row.get('metadata') or {})
    apply_ref_kl = training_family == 'general' and joint_component == 'general'
    general_route = (
        'specialist_hard'
        if (apply_ref_kl and general_hard_supervised)
        else ('anchor_pure_kl' if apply_ref_kl else 'none')
    )
    meta['training_family'] = training_family
    meta['joint_component'] = joint_component
    meta['general_hard_supervised'] = bool(general_hard_supervised)
    meta['routing'] = {
        **dict(meta.get('routing') or {}),
        'training_family': training_family,
        'joint_component': joint_component,
        'apply_ref_kl': apply_ref_kl,
        'general_hard_supervised': bool(general_hard_supervised),
        'general_route': general_route,
    }
    stamped = {**row, 'metadata': meta}
    ensure_v1_record(stamped, require_taxonomy=False)
    validate_shield_jev_routing(stamped, hard_threshold=hard_threshold, require_routing=True)
    return stamped


def _pick_rows(
    rows: list[dict[str, Any]],
    quota: int,
    *,
    rng: random.Random,
    with_replacement: bool,
    use_waterfill: bool = True,
    source_caps: dict[str, int] | None = None,
    max_per_source_share: float | None = None,
    cluster_balanced: bool = False,
) -> list[dict[str, Any]]:
    if quota <= 0:
        return []
    if not rows:
        raise ValueError(f'Cannot sample {quota} rows from an empty pool')
    if not with_replacement and len(rows) < quota:
        raise ValueError(f'Pool too small for sampling without replacement: {len(rows)} < {quota}')

    caps_map = dict(source_caps or {})
    share_cap = int(quota * max_per_source_share) if max_per_source_share is not None else None
    if share_cap is not None:
        share_cap = max(1, share_cap)

    if cluster_balanced:
        by_cluster: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            meta = r.get('metadata') or {}
            cid = meta.get('cluster_id', meta.get('semantic_cluster', r.get('source_id', 'unknown')))
            by_cluster[cid].append(r)
        for bucket in by_cluster.values():
            rng.shuffle(bucket)
        cids = sorted(by_cluster, key=lambda x: str(x))
        rng.shuffle(cids)
        ptrs = {c: 0 for c in cids}
        src_taken: Counter[str] = Counter()
        selected: list[dict[str, Any]] = []
        leftovers: list[dict[str, Any]] = []
        active = list(cids)
        while len(selected) < quota and active:
            next_active = []
            for c in active:
                bucket = by_cluster[c]
                p = ptrs[c]
                while p < len(bucket):
                    cand = bucket[p]
                    p += 1
                    src = str(cand.get('source_id', 'unknown'))
                    limit = caps_map.get(src, share_cap)
                    if limit is None or src_taken[src] < limit:
                        selected.append(cand)
                        src_taken[src] += 1
                        break
                    leftovers.append(cand)
                ptrs[c] = p
                if p < len(bucket):
                    next_active.append(c)
                if len(selected) >= quota:
                    break
            active = next_active
        if len(selected) < quota:
            rng.shuffle(leftovers)
            selected.extend(leftovers[: quota - len(selected)])
        if len(selected) < quota and with_replacement:
            selected.extend(rng.choices(rows, k=quota - len(selected)))
        if len(selected) != quota:
            raise ValueError(f'Cluster-balanced sampling fell short: {len(selected)} < {quota}')
        return selected

    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get('source_id', 'unknown'))].append(r)
    for bucket in by_src.values():
        rng.shuffle(bucket)

    if use_waterfill and not with_replacement:
        eff_caps: dict[str, int] = {}
        for src, bucket in by_src.items():
            cap = len(bucket)
            if src in caps_map:
                cap = min(cap, int(caps_map[src]))
            if share_cap is not None:
                cap = min(cap, share_cap)
            eff_caps[src] = cap
        alloc = waterfill(eff_caps, quota)
        chosen: list[dict[str, Any]] = []
        used_per_src: Counter[str] = Counter()
        for src in sorted(by_src):
            take = alloc.get(src, 0)
            chosen.extend(by_src[src][:take])
            used_per_src[src] = take
        if len(chosen) < quota:
            # Relax soft share cap only if hard supply would otherwise fall short.
            rem = [r for src in sorted(by_src) for r in by_src[src][used_per_src[src] :]]
            rng.shuffle(rem)
            chosen.extend(rem[: quota - len(chosen)])
        if len(chosen) != quota:
            raise ValueError(f'Waterfill sampling fell short: {len(chosen)} < {quota}')
        return chosen

    if with_replacement:
        return rng.choices(rows, k=quota)
    pool_copy = list(rows)
    rng.shuffle(pool_copy)
    return pool_copy[:quota]


def _apply_reviewed_grc_augmentations(
    rows: list[dict[str, Any]],
    *,
    qv_path: str | None,
    qv_rate: float,
    vv_path: str | None,
    vv_rate: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply reviewed question-variants and verbalizer-variants in-place on ordinary GRC rows."""
    stats = {'question_variants_applied': 0, 'verbalizer_variants_applied': 0}
    if not rows or (not qv_path and not vv_path):
        return rows, stats

    qv_map: dict[tuple[str, str], list[str]] = {}
    if qv_path and qv_rate > 0.0:
        qv_doc = json.loads(Path(qv_path).read_text(encoding='utf-8'))
        for item in qv_doc.get('templates') or []:
            src = str(item.get('source_id') or '')
            orig_q = str(item.get('question') or '')
            variants = [str(v['text']) for v in (item.get('train') or []) if isinstance(v, dict) and v.get('text')]
            if src and orig_q and variants:
                qv_map[(src, orig_q)] = variants

    vv_map: dict[tuple[str, tuple[str, ...]], list[list[str]]] = {}
    if vv_path and vv_rate > 0.0:
        vv_doc = json.loads(Path(vv_path).read_text(encoding='utf-8'))
        for item in vv_doc.get('mappings') or []:
            src = str(item.get('source_id') or '')
            orig_opts = tuple(str(o) for o in (item.get('options') or []))
            variants = [
                [str(o) for o in v['options']]
                for v in (item.get('variants') or [])
                if isinstance(v, dict) and len(v.get('options') or []) == len(orig_opts)
            ]
            if src and orig_opts and variants:
                vv_map[(src, orig_opts)] = variants

    out: list[dict[str, Any]] = []
    for row in rows:
        cur = row
        src = str(cur.get('source_id') or '')
        if qv_map and cur.get('kind') != 'multi-choice':
            q_cands = qv_map.get((src, str(cur.get('question') or '')))
            if q_cands and rng.random() < qv_rate:
                cur = {**cur, 'question': rng.choice(q_cands)}
                stats['question_variants_applied'] += 1
        if vv_map and cur.get('kind') == 'choice':
            opts_key = (src, tuple(str(o) for o in (cur.get('options') or [])))
            v_cands = vv_map.get(opts_key)
            if v_cands and rng.random() < vv_rate:
                cur = {**cur, 'options': list(rng.choice(v_cands))}
                stats['verbalizer_variants_applied'] += 1
        out.append(cur)
    return out, stats


def _pick_grc_backfill(
    rows: list[dict[str, Any]],
    quota: int,
    *,
    rng: random.Random,
    max_yuri_share: float,
    max_per_source: int,
    with_replacement: bool,
) -> list[dict[str, Any]]:
    if quota <= 0:
        return []
    if not rows:
        raise ValueError(f'grc_backfill pool is empty for quota={quota}')
    if not with_replacement and len(rows) < quota:
        raise ValueError(f'grc_backfill pool too small: {len(rows)} < {quota}')

    max_yuri = int(quota * max_yuri_share)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get('source_id', 'unknown'))].append(r)
    for bucket in by_src.values():
        rng.shuffle(bucket)

    non_yuri = sorted(s for s in by_src if not s.startswith('yuri_v3/'))
    yuri = sorted(s for s in by_src if s.startswith('yuri_v3/'))
    rng.shuffle(non_yuri)
    rng.shuffle(yuri)

    selected: list[dict[str, Any]] = []
    src_taken: Counter[str] = Counter()
    yuri_taken = 0

    def _rr(srcs: list[str], cap_total: int, cap_src: int, is_yuri: bool) -> None:
        nonlocal yuri_taken
        ptrs = {s: 0 for s in srcs}
        active = list(srcs)
        while len(selected) < cap_total and active:
            next_active = []
            for s in active:
                if is_yuri and yuri_taken >= max_yuri:
                    return
                if src_taken[s] >= cap_src:
                    continue
                bucket = by_src[s]
                p = ptrs[s]
                if p < len(bucket):
                    selected.append(bucket[p])
                    ptrs[s] = p + 1
                    src_taken[s] += 1
                    if is_yuri:
                        yuri_taken += 1
                    if ptrs[s] < len(bucket) and src_taken[s] < cap_src:
                        next_active.append(s)
                if len(selected) >= cap_total:
                    break
            active = next_active

    _rr(non_yuri, quota - max_yuri, max_per_source, is_yuri=False)
    _rr(yuri, quota, min(max_per_source, 1000), is_yuri=True)
    if len(selected) < quota:
        used_ids = {id(x) for x in selected}
        rem = [x for s in non_yuri for x in by_src[s] if id(x) not in used_ids]
        rem += [x for s in yuri for x in by_src[s] if id(x) not in used_ids]
        rng.shuffle(rem)
        selected.extend(rem[: quota - len(selected)])
    if len(selected) < quota and with_replacement:
        selected.extend(rng.choices(rows, k=quota - len(selected)))
    if len(selected) != quota:
        raise ValueError(f'grc_backfill sampling fell short: {len(selected)} < {quota}')
    return selected


def _extract_refusal_pairs(
    rows: list[dict[str, Any]],
    *,
    rejected: Counter[str],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Group refusal rows by pair_id and retain only complete (present, missing) pairs."""
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        meta = r.get('metadata') or {}
        info = meta.get('shield_jev_abstention') or meta.get('abstention_v6')
        if not isinstance(info, dict):
            rejected['refusal_missing_metadata'] += 1
            continue
        pid = str(info.get('pair_id') or '')
        role = info.get('role')
        if not pid or role not in ('present', 'missing'):
            rejected['refusal_invalid_metadata'] += 1
            continue
        if role not in by_pair[pid]:
            by_pair[pid][role] = r
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pid in sorted(by_pair):
        roles = by_pair[pid]
        if 'present' in roles and 'missing' in roles:
            pairs.append((roles['present'], roles['missing']))
        else:
            rejected['refusal_orphan_half_pair'] += 1
    return pairs


def _validate_slot_quotas(params: dict[str, Any]) -> dict[str, int]:
    steps = int(params.get('steps', 0))
    global_batch = int(params.get('global_batch', 0))
    if steps < 1:
        raise ValueError('mixture/shield_jev_slotted requires steps >= 1')
    if global_batch < 2 or global_batch % 2 != 0:
        raise ValueError('mixture/shield_jev_slotted requires even global_batch >= 2')

    slots = params.get('slots') or {}
    gen_per_step = int(params.get('general_per_step', 0))
    grc_main_ps = int((slots.get('grc_main') or {}).get('per_step_quota', 0))
    grc_backfill_ps = int((slots.get('grc_backfill') or {}).get('per_step_quota', 0))
    mc_ps = int((slots.get('multi_choice') or {}).get('per_step_quota', 0))
    ref_pairs_ps = int((slots.get('refusal_pairs') or {}).get('pairs_per_step', 0))

    step_sum = gen_per_step + grc_main_ps + grc_backfill_ps + mc_ps + 2 * ref_pairs_ps
    if step_sum != global_batch:
        raise ValueError(
            f'Per-step quotas must sum to global_batch={global_batch}: '
            f'general({gen_per_step}) + grc_main({grc_main_ps}) + grc_backfill({grc_backfill_ps}) '
            f'+ multi_choice({mc_ps}) + 2*refusal_pairs({2 * ref_pairs_ps}) = {step_sum}'
        )

    total_gen = gen_per_step * steps
    spec_total = int((slots.get('general_specialist') or {}).get('total_quota', 0))
    anchor_cfg = slots.get('general_anchor') or {}
    anchor_total = (
        int(anchor_cfg['total_quota'])
        if anchor_cfg.get('total_quota') is not None
        else (total_gen - spec_total)
    )
    if spec_total < 0 or anchor_total < 0 or spec_total + anchor_total != total_gen:
        raise ValueError(
            f'general_anchor({anchor_total}) + general_specialist({spec_total}) must equal '
            f'general_per_step * steps ({total_gen})'
        )
    return {
        'steps': steps,
        'global_batch': global_batch,
        'total_rows': steps * global_batch,
        'general_per_step': gen_per_step,
        'general_anchor_total': anchor_total,
        'general_specialist_total': spec_total,
        'grc_main_total': grc_main_ps * steps,
        'grc_backfill_total': grc_backfill_ps * steps,
        'multi_choice_total': mc_ps * steps,
        'refusal_pairs_total': ref_pairs_ps * steps,
        'refusal_rows_total': 2 * ref_pairs_ps * steps,
        'grc_main_per_step': grc_main_ps,
        'grc_backfill_per_step': grc_backfill_ps,
        'multi_choice_per_step': mc_ps,
        'refusal_pairs_per_step': ref_pairs_ps,
    }


def _describe(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    quotas = _validate_slot_quotas(params)
    slots = params.get('slots') or {}
    return {
        'output_dir': params.get('output_dir'),
        'quotas': quotas,
        'length_mode': params.get('length_mode', 'tokenizer'),
        'tokenizer': params.get('tokenizer'),
        'max_length': int(params.get('max_length', 16384)),
        'order_strategy': str(params.get('order_strategy') or 'random'),
        'slot_pool_counts': {
            name: len((slots.get(name) or {}).get('pools') or [])
            + len((slots.get(name) or {}).get('incremental_pools') or [])
            for name in (
                'general_anchor',
                'general_specialist',
                'grc_main',
                'grc_backfill',
                'multi_choice',
                'refusal_pairs',
            )
        },
        'mc_exclude_sources': sorted(
            DEFAULT_MC_EXCLUDE | set((slots.get('multi_choice') or {}).get('exclude_sources') or [])
        ),
    }


def _validate(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if not params.get('output_dir'):
        raise ValueError('mixture/shield_jev_slotted requires output_dir')
    quotas = _validate_slot_quotas(params)
    length_mode = str(params.get('length_mode', 'tokenizer'))
    if length_mode not in ('tokenizer', 'approx'):
        raise ValueError(f'Unsupported length_mode {length_mode!r}; expected "tokenizer" or "approx"')
    if length_mode == 'tokenizer' and not params.get('tokenizer'):
        raise ValueError('mixture/shield_jev_slotted requires tokenizer path when length_mode="tokenizer"')
    _parse_mixer_cooldown(params)
    _parse_order_strategy(params)

    slots = params.get('slots') or {}
    global_exc = set(EXCLUDED_SOURCES_DEFAULT) | set(params.get('global_exclude_sources') or [])
    slot_specs = (
        ('general_anchor', quotas['general_anchor_total']),
        ('general_specialist', quotas['general_specialist_total']),
        ('grc_main', quotas['grc_main_total']),
        ('grc_backfill', quotas['grc_backfill_total']),
        ('multi_choice', quotas['multi_choice_total']),
        ('refusal_pairs', quotas['refusal_pairs_total']),
    )
    missing_files: list[str] = []
    for slot_name, need in slot_specs:
        if need <= 0:
            continue
        cfg = slots.get(slot_name) or {}
        pools = list(cfg.get('pools') or []) + list(cfg.get('incremental_pools') or [])
        if not pools:
            raise ValueError(f'Slot {slot_name!r} has quota={need} but no configured pools')
        for entry in pools:
            if isinstance(entry, dict) and entry.get('enabled', True) is False:
                continue
            if isinstance(entry, dict) and entry.get('manifest_json'):
                mp = Path(entry['manifest_json'])
                if not mp.is_file():
                    missing_files.append(str(mp))
                    continue
                for p, _, _ in _iter_pool_entries([entry], exclude_sources=global_exc):
                    if not p.is_file():
                        missing_files.append(str(p))
            else:
                p = Path(entry['path'] if isinstance(entry, dict) else entry)
                if not p.is_file():
                    missing_files.append(str(p))

    for ann_p in params.get('annotations') or []:
        if not Path(ann_p).is_file():
            missing_files.append(str(ann_p))

    if missing_files and not bool(params.get('allow_missing_paths_in_validate', False)):
        raise FileNotFoundError(f'Missing input file(s): {missing_files[:5]} (total {len(missing_files)})')

    return {
        'valid': True,
        'quotas': quotas,
        'missing_files_count': len(missing_files),
    }


_ORDER_STRATEGIES = ('random', 'easy_to_hard', 'hard_to_easy', 'two_stage_cooldown')
_DEFAULT_ORDER_SLOTS = ('general_specialist', 'general_anchor', 'grc_main', 'grc_backfill', 'multi_choice')


def _parse_order_strategy(params: dict[str, Any]) -> dict[str, Any]:
    """Validate optional curriculum / cooldown sample ordering configuration."""
    strategy = str(params.get('order_strategy') or 'random').strip().lower()
    if strategy not in _ORDER_STRATEGIES:
        raise ValueError(
            f'mixture/shield_jev_slotted order_strategy must be one of {_ORDER_STRATEGIES}, got {strategy!r}'
        )
    cooldown_frac = float(params.get('order_cooldown_fraction', 0.2))
    if not (0.0 < cooldown_frac < 1.0):
        raise ValueError(f'order_cooldown_fraction must be in (0, 1), got {cooldown_frac!r}')
    noise = float(params.get('order_noise', 0.0))
    if noise < 0.0:
        raise ValueError(f'order_noise must be >= 0.0, got {noise!r}')
    raw_slots = params.get('order_slots')
    if raw_slots is None:
        order_slots = list(_DEFAULT_ORDER_SLOTS)
    else:
        order_slots = [str(s) for s in raw_slots]
    return {
        'strategy': strategy,
        'cooldown_fraction': cooldown_frac,
        'noise': noise,
        'slots': order_slots,
    }


def _extract_row_gold_prob(row: dict[str, Any]) -> tuple[float, bool]:
    """Extract sample difficulty proxy (higher = easier) from row/metadata.

    Returns ``(gold_prob, found_explicit_score)``.
    """
    meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
    for container in (row, meta):
        for key in (
            'gold_prob',
            'gp',
            'difficulty_gold_prob',
            'model_gold_prob',
            'qwen35_0.8b_gold_prob',
            'qwen35_9b_gold_prob',
            'base_gold_prob',
        ):
            val = container.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return max(0.0, min(1.0, float(val))), True
    diff = meta.get('difficulty')
    if isinstance(diff, (int, float)) and not isinstance(diff, bool):
        return max(0.0, min(1.0, 1.0 - float(diff))), True
    return 0.5, False


def _order_slot_indices(
    indices: list[int],
    all_rows: list[dict[str, Any]],
    *,
    order_cfg: dict[str, Any],
    slot_name: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Reorder a slot's row indices in-place according to ``order_cfg``."""
    rng.shuffle(indices)
    strategy = order_cfg['strategy']
    if strategy == 'random' or not indices or slot_name not in order_cfg['slots']:
        return {'applied': False, 'count': len(indices)}

    noise = order_cfg['noise']
    scored_count = 0
    scores: dict[int, float] = {}
    raw_gp: dict[int, float] = {}
    for idx in indices:
        gp, found = _extract_row_gold_prob(all_rows[idx])
        if found:
            scored_count += 1
        raw_gp[idx] = gp
        jitter = rng.uniform(-noise, noise) if noise > 0.0 else 0.0
        scores[idx] = gp + jitter

    if strategy == 'easy_to_hard':
        indices.sort(key=lambda idx: scores[idx], reverse=True)
    elif strategy == 'hard_to_easy':
        indices.sort(key=lambda idx: scores[idx], reverse=False)
    elif strategy == 'two_stage_cooldown':
        n = len(indices)
        n_cool = max(1, min(n - 1, int(round(n * order_cfg['cooldown_fraction'])))) if n >= 2 else 0
        # Highest gold_prob (easiest/cleanest) go into the final cooldown tail; both segments shuffled internally.
        ranked = sorted(indices, key=lambda idx: scores[idx], reverse=False)
        front = ranked[: n - n_cool]
        tail = ranked[n - n_cool :]
        rng.shuffle(front)
        rng.shuffle(tail)
        indices[:] = front + tail

    head_n = max(1, len(indices) // 5)
    head_mean = sum(raw_gp[i] for i in indices[:head_n]) / head_n
    tail_mean = sum(raw_gp[i] for i in indices[-head_n:]) / head_n
    return {
        'applied': True,
        'strategy': strategy,
        'count': len(indices),
        'scored_rows': scored_count,
        'scored_ratio': round(scored_count / max(1, len(indices)), 4),
        'head_20pct_mean_gp': round(head_mean, 4),
        'tail_20pct_mean_gp': round(tail_mean, 4),
    }


def _parse_mixer_cooldown(params: dict[str, Any]) -> tuple[float, float] | None:
    """Validate optional Clean Cooldown config shifting Type-G2 Pure-KL anchor into final steps."""
    raw = params.get('cooldown')
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError('mixture/shield_jev_slotted cooldown must be a JSON object')
    if raw.get('enabled', True) is False:
        return None
    start_frac = float(raw.get('start_fraction', 0.75))
    spec_scale = float(raw.get('specialist_scale', 0.5))
    if not (0.0 < start_frac < 1.0):
        raise ValueError(f'cooldown.start_fraction must be in (0, 1), got {start_frac!r}')
    if not (0.0 <= spec_scale <= 1.0):
        raise ValueError(f'cooldown.specialist_scale must be in [0, 1], got {spec_scale!r}')
    return start_frac, spec_scale


def _plan_specialist_per_step(
    steps: int,
    total_spec: int,
    general_per_step: int,
    cooldown_cfg: tuple[float, float] | None,
    rng: random.Random,
) -> tuple[list[int], dict[str, Any] | None]:
    """Compute exact per-step Type-G1 count guaranteeing sum == total_spec and 0 <= n_spec <= general_per_step."""
    if cooldown_cfg is None or steps < 2 or total_spec == 0 or cooldown_cfg[1] == 1.0:
        spec_base, spec_rem = divmod(total_spec, steps)
        bonus_steps = set(rng.sample(range(steps), spec_rem)) if spec_rem > 0 else set()
        return [spec_base + (1 if st in bonus_steps else 0) for st in range(steps)], None

    start_frac, spec_scale = cooldown_cfg
    cool_start = max(1, min(steps - 1, int(round(steps * start_frac))))
    pre_steps = cool_start
    cool_steps = steps - cool_start

    target_cool = int(round(total_spec * (cool_steps / steps) * spec_scale))
    lo_cool = max(0, total_spec - pre_steps * general_per_step)
    hi_cool = min(total_spec, cool_steps * general_per_step)
    cool_spec = max(lo_cool, min(hi_cool, target_cool))
    pre_spec = total_spec - cool_spec

    pre_base, pre_rem = divmod(pre_spec, pre_steps)
    pre_bonus = set(rng.sample(range(pre_steps), pre_rem)) if pre_rem > 0 else set()
    cool_base, cool_rem = divmod(cool_spec, cool_steps)
    cool_bonus = set(rng.sample(range(cool_steps), cool_rem)) if cool_rem > 0 else set()

    plan = [pre_base + (1 if i in pre_bonus else 0) for i in range(pre_steps)] + [
        cool_base + (1 if i in cool_bonus else 0) for i in range(cool_steps)
    ]
    if len(plan) != steps or sum(plan) != total_spec or any(n < 0 or n > general_per_step for n in plan):
        raise AssertionError('Specialist step schedule violated exact quota invariants')
    meta = {
        'start_fraction': start_frac,
        'specialist_scale': spec_scale,
        'cooldown_start_step': cool_start,
        'pre_steps': pre_steps,
        'cooldown_steps': cool_steps,
        'pre_specialist_rows': pre_spec,
        'cooldown_specialist_rows': cool_spec,
        'pre_anchor_rows': pre_steps * general_per_step - pre_spec,
        'cooldown_anchor_rows': cool_steps * general_per_step - cool_spec,
    }
    return plan, meta


def _pair_step_units(
    step_non_refusal: list[int],
    step_refusal_pairs: list[tuple[int, int]],
    rows: list[dict[str, Any]],
    lengths: list[int],
    *,
    rng: random.Random,
) -> list[int]:
    """Arrange step into 2-row microbatch units: atomic refusal pairs + length-paired multi-choice + length-paired ordinary."""
    if len(step_non_refusal) % 2 != 0:
        raise ValueError(f'Non-refusal count in step must be even (got {len(step_non_refusal)})')
    mc_keys = [k for k in step_non_refusal if rows[k].get('kind') == 'multi-choice']
    ord_keys = [k for k in step_non_refusal if rows[k].get('kind') != 'multi-choice']
    units: list[tuple[int, int]] = []
    if len(mc_keys) % 2 == 0 and len(ord_keys) % 2 == 0:
        mc_keys.sort(key=lambda idx: (-lengths[idx], idx))
        ord_keys.sort(key=lambda idx: (-lengths[idx], idx))
        units.extend((mc_keys[i], mc_keys[i + 1]) for i in range(0, len(mc_keys), 2))
        units.extend((ord_keys[i], ord_keys[i + 1]) for i in range(0, len(ord_keys), 2))
    else:
        ordered = sorted(step_non_refusal, key=lambda idx: (-lengths[idx], idx))
        units.extend((ordered[i], ordered[i + 1]) for i in range(0, len(ordered), 2))
    units.extend(step_refusal_pairs)
    rng.shuffle(units)
    flat: list[int] = []
    for a, b in units:
        flat.append(a)
        flat.append(b)
    return flat


def _write_indexed_rows(
    out_dir: Path,
    rows: list[dict[str, Any]],
    raw_lines: list[bytes],
    lengths: list[int],
    logical: list[int],
    *,
    quotas: dict[str, int],
    max_length: int,
    exact_token_lengths: bool,
    extra_summary: dict[str, Any],
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    order = np.empty(len(logical), dtype='<u4')
    family_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    supervision_counts: Counter[str] = Counter()
    comp_counts: Counter[str] = Counter()
    hard_general_count = 0

    with (
        (out_dir / 'train.jsonl').open('wb', buffering=32 << 20) as data_out,
        (out_dir / 'train.offsets.bin').open('wb') as off_out,
        (out_dir / 'train.lengths.bin').open('wb') as len_out,
    ):
        physical = 0
        for physical_family in ('grc', 'general'):
            for pos, key in enumerate(logical):
                row = rows[key]
                meta = row.get('metadata') or {}
                family = meta['training_family']
                if family != physical_family:
                    continue
                order[pos] = physical
                physical += 1
                off_out.write(struct.pack('<Q', data_out.tell()))
                len_out.write(struct.pack('<I', lengths[key]))
                data_out.write(raw_lines[key])
                family_counts[family] += 1
                source_counts[str(row.get('source_id', 'unknown'))] += 1
                supervision_counts[_row_supervision_label(row)] += 1
                comp_counts[str(meta.get('joint_component', family))] += 1
                if family == 'general' and meta.get('general_hard_supervised'):
                    hard_general_count += 1

    if physical != len(logical):
        raise RuntimeError(f'Physical row count mismatch: {physical} != {len(logical)}')
    with (out_dir / 'train.order.npy').open('wb') as fp:
        np.save(fp, order, allow_pickle=False)

    names_map = {
        'data': 'train.jsonl',
        'lengths': 'train.lengths.bin',
        'offsets': 'train.offsets.bin',
        'order': 'train.order.npy',
    }
    stats = {}
    for key, name in names_map.items():
        st = (out_dir / name).stat()
        stats[key] = {'path': name, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}

    manifest = {
        'schema': INDEXED_SCHEMA,
        'ready_for_training': exact_token_lengths,
        'exact_token_lengths': exact_token_lengths,
        'grc_rows': family_counts['grc'],
        'general_rows': family_counts['general'],
        'general_hard_supervised_rows': hard_general_count,
        'training_family_validated': True,
        'training_family_counts': dict(family_counts),
        'supervision_counts': dict(supervision_counts),
        'component_counts': dict(comp_counts),
        'splits': {
            'train': {
                'rows': len(logical),
                'source_counts': dict(source_counts),
                **stats,
            }
        },
    }
    manifest_path = write_json_atomic(out_dir / 'manifest.json', manifest)

    # Readback invariant verification across every step
    steps = quotas['steps']
    global_batch = quotas['global_batch']
    exp_gen = quotas['general_per_step']
    grc_boundary = manifest['grc_rows']
    loaded_order = np.load(out_dir / 'train.order.npy', allow_pickle=False)
    if len(loaded_order) != steps * global_batch:
        raise AssertionError(f'order length {len(loaded_order)} != {steps * global_batch}')
    for st_idx in range(steps):
        s0 = st_idx * global_batch
        s1 = s0 + global_batch
        gen_n = int((loaded_order[s0:s1] >= grc_boundary).sum())
        if gen_n != exp_gen:
            raise AssertionError(f'Step {st_idx}: expected {exp_gen} general rows, got {gen_n}')
        for offset in range(0, global_batch, 2):
            r0 = rows[logical[s0 + offset]]
            r1 = rows[logical[s0 + offset + 1]]
            c0 = (r0.get('metadata') or {}).get('joint_component')
            c1 = (r1.get('metadata') or {}).get('joint_component')
            if (c0 == 'refusal') != (c1 == 'refusal'):
                raise AssertionError(f'Step {st_idx} pair slot {offset}: refusal pair split')
            if c0 == 'refusal':
                i0 = (r0['metadata'].get('shield_jev_abstention') or r0['metadata'].get('abstention_v6'))
                i1 = (r1['metadata'].get('shield_jev_abstention') or r1['metadata'].get('abstention_v6'))
                if i0['pair_id'] != i1['pair_id'] or {i0['role'], i1['role']} != {'present', 'missing'}:
                    raise AssertionError(f'Step {st_idx} pair slot {offset}: mismatched refusal pair')

    if max(lengths) > max_length:
        raise AssertionError(f'Max token length {max(lengths)} exceeds max_length={max_length}')

    summary = {
        'plugin': 'mixture/shield_jev_slotted',
        'manifest_path': str(manifest_path),
        'steps': steps,
        'global_batch': global_batch,
        'rows': len(logical),
        'exact_token_lengths': exact_token_lengths,
        'family_counts': dict(family_counts),
        'component_counts': dict(comp_counts),
        'supervision_counts': dict(supervision_counts),
        'general_hard_supervised_rows': hard_general_count,
        'general_anchor_rows': family_counts['general'] - hard_general_count,
        'distinct_sources': len(source_counts),
        'top20_sources': source_counts.most_common(20),
        'stream_tokens': int(sum(lengths[k] for k in logical)),
        'max_length': int(max(lengths[k] for k in logical)),
        'readback_verified': True,
        **extra_summary,
    }
    write_json_atomic(out_dir / 'summary.json', summary)
    write_json_atomic(out_dir / 'sampling-receipt.json', summary)
    return summary


def _run(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    _validate(params, ctx)
    quotas = _validate_slot_quotas(params)
    seed = int(params.get('seed', 42))
    rng = random.Random(seed)
    out_dir = Path(params['output_dir'])
    max_length = int(params.get('max_length', 16384))
    length_mode = str(params.get('length_mode', 'tokenizer'))
    tokenizer_path = params.get('tokenizer')
    workers = int(params.get('length_workers', 16))
    modality_filter = params.get('modality', ctx.get('modality_scope', 'text'))
    global_exc = set(EXCLUDED_SOURCES_DEFAULT) | set(params.get('global_exclude_sources') or [])
    ann_map = _load_merged_annotations(params.get('annotations') or [])
    slots = params.get('slots') or {}
    rejected: Counter[str] = Counter()

    def _prefilter_length(rows_in: list[dict[str, Any]], slot_label: str, *, cap_length: int | None = None) -> list[dict[str, Any]]:
        """Only invoke exact tokenization on borderline long candidates before sampling to avoid O(millions) tokenization."""
        if not rows_in:
            return []
        limit = cap_length if cap_length is not None else max_length
        safe_approx = int(limit * 0.55)
        short_rows: list[dict[str, Any]] = []
        borderline: list[dict[str, Any]] = []
        for r in rows_in:
            if _approx_token_length(r) <= safe_approx:
                short_rows.append(r)
            else:
                borderline.append(r)
        if not borderline:
            return short_rows
        _, bl_lens = _compute_lengths(
            borderline,
            length_mode=length_mode,
            tokenizer_path=tokenizer_path,
            workers=workers,
        )
        kept_bl: list[dict[str, Any]] = []
        for r, ln in zip(borderline, bl_lens):
            if ln <= 0 or ln > limit:
                rejected[f'{slot_label}_overlong'] += 1
                continue
            kept_bl.append(r)
        return short_rows + kept_bl

    # 1B. General Specialist (Type-G1)
    spec_cfg = slots.get('general_specialist') or {}
    hard_thr = float(spec_cfg.get('hard_threshold', GENERAL_HARD_THRESHOLD_DEFAULT))
    spec_rows: list[dict[str, Any]] = []
    if quotas['general_specialist_total'] > 0:
        spec_exc = global_exc | set(spec_cfg.get('exclude_sources') or [])
        raw_spec = _load_slot_rows(
            spec_cfg.get('pools') or [],
            ann_map=ann_map,
            exclude_sources=spec_exc,
            rejected=rejected,
            modality_filter=modality_filter,
        )
        valid_spec = []
        for r in raw_spec:
            if r.get('kind') == 'multi-choice':
                rejected['specialist_mc_dropped'] += 1
                continue
            if max(float(v) for v in r['target']) < hard_thr:
                rejected['specialist_soft_dropped'] += 1
                continue
            valid_spec.append(
                _stamp_routing(
                    r,
                    training_family='general',
                    joint_component='general',
                    general_hard_supervised=True,
                    hard_threshold=hard_thr,
                )
            )
        valid_spec = _prefilter_length(valid_spec, 'general_specialist')
        spec_rows = _pick_rows(
            valid_spec,
            quotas['general_specialist_total'],
            rng=rng,
            with_replacement=bool(spec_cfg.get('with_replacement', False)),
            use_waterfill=bool(spec_cfg.get('waterfill_by_source', False)),
            source_caps=spec_cfg.get('source_caps'),
            max_per_source_share=spec_cfg.get('max_per_source_share'),
        )

    # 1A. General Anchor (Type-G2)
    anc_cfg = slots.get('general_anchor') or {}
    anc_rows: list[dict[str, Any]] = []
    if quotas['general_anchor_total'] > 0:
        anc_exc = global_exc | set(anc_cfg.get('exclude_sources') or [])
        raw_anc = _load_slot_rows(
            anc_cfg.get('pools') or [],
            ann_map=ann_map,
            exclude_sources=anc_exc,
            rejected=rejected,
            modality_filter=modality_filter,
            rng=rng,
        )
        valid_anc = []
        for r in raw_anc:
            if r.get('kind') == 'multi-choice':
                rejected['anchor_mc_dropped'] += 1
                continue
            valid_anc.append(
                _stamp_routing(
                    r,
                    training_family='general',
                    joint_component='general',
                    general_hard_supervised=False,
                    hard_threshold=hard_thr,
                )
            )
        valid_anc = _prefilter_length(valid_anc, 'general_anchor')
        valid_anc = _apply_t2_cap(
            valid_anc,
            quotas['general_anchor_total'],
            max_t2_share=anc_cfg.get('t2_matching_max_share', 0.05),
            extra_t2_sources=set(anc_cfg.get('t2_matching_sources') or []),
            rng=rng,
            rejected=rejected,
        )
        anc_rows = _pick_rows(
            valid_anc,
            quotas['general_anchor_total'],
            rng=rng,
            with_replacement=bool(anc_cfg.get('with_replacement', False)),
            use_waterfill=True,
            source_caps=anc_cfg.get('source_caps'),
            max_per_source_share=anc_cfg.get('max_per_source_share', 0.05),
            cluster_balanced=bool(anc_cfg.get('cluster_balanced', True)),
        )

    # 2A. GRC Main
    grc_cfg = slots.get('grc_main') or {}
    grc_rows: list[dict[str, Any]] = []
    grc_domain_quotas: dict[str, int] = {}
    grc_tier_quotas: dict[str, int] = {}
    aug_stats: dict[str, int] = {'question_variants_applied': 0, 'verbalizer_variants_applied': 0}
    if quotas['grc_main_total'] > 0:
        grc_exc = global_exc | set(grc_cfg.get('exclude_sources') or [])
        source_tiers = grc_cfg.get('source_tiers')
        use_domain_balance = bool(grc_cfg.get('domain_balanced', False))
        dom_bal_cfg = (
            {
                'domain_min_share': float(grc_cfg.get('domain_min_share', 0.03)),
                'domain_balance_alpha': float(grc_cfg.get('domain_balance_alpha', 0.0)),
                'small_source_max_repeat': int(grc_cfg.get('small_source_max_repeat', 3)),
                'small_source_repeat_below': int(grc_cfg.get('small_source_repeat_below', 1500)),
            }
            if use_domain_balance
            else None
        )
        raw_grc = _load_slot_rows(
            grc_cfg.get('pools') or [],
            ann_map=ann_map,
            exclude_sources=grc_exc,
            rejected=rejected,
            modality_filter=modality_filter,
            manifest_target_budget=None if grc_cfg.get('domain_shares') else quotas['grc_main_total'],
            manifest_domain_balance=None if source_tiers else dom_bal_cfg,
            manifest_source_tiers=source_tiers,
            exclude_kinds={'multi-choice'},
            rng=rng,
        )
        valid_grc = [
            _stamp_routing(
                r,
                training_family='grc',
                joint_component='grc',
                general_hard_supervised=False,
                hard_threshold=hard_thr,
            )
            for r in raw_grc
            if r.get('kind') != 'multi-choice'
        ]
        has_grc_aug = bool(grc_cfg.get('question_variants_file') or grc_cfg.get('verbalizer_variants_file'))
        valid_grc = _prefilter_length(
            valid_grc,
            'grc_main',
            cap_length=(max_length - 256) if has_grc_aug else max_length,
        )
        domain_shares = grc_cfg.get('domain_shares')
        if source_tiers:
            tier_total = sum(int(t.get('quota', 0)) for t in source_tiers)
            if tier_total != quotas['grc_main_total']:
                raise ValueError(
                    f"grc_main source_tiers quota sum {tier_total} != grc_main_total {quotas['grc_main_total']}"
                )
            explicit_srcs: set[str] = set()
            for t in source_tiers:
                if not t.get('rest'):
                    explicit_srcs.update(str(s) for s in (t.get('sources') or []))
            dom_counter: Counter[str] = Counter()
            for t_idx, tier in enumerate(source_tiers):
                t_name = str(tier.get('name') or f'tier_{t_idx + 1}')
                tq = int(tier.get('quota', 0))
                if tq <= 0:
                    continue
                if tier.get('rest'):
                    t_rows = [r for r in valid_grc if str(r.get('source_id', '')) not in explicit_srcs]
                else:
                    t_set = {str(s) for s in (tier.get('sources') or [])}
                    t_rows = [r for r in valid_grc if str(r.get('source_id', '')) in t_set]
                if tier.get('domain_balanced'):
                    picked_t, t_dom_q = _pick_domain_balanced_rows(
                        t_rows,
                        tq,
                        rng=rng,
                        domain_min_share=float(tier.get('domain_min_share', 0.03)),
                        domain_balance_alpha=float(tier.get('domain_balance_alpha', 0.0)),
                        small_source_max_repeat=int(tier.get('small_source_max_repeat', 3)),
                        small_source_repeat_below=int(tier.get('small_source_repeat_below', 1500)),
                    )
                    for dom, cnt in t_dom_q.items():
                        dom_counter[dom] += cnt
                else:
                    picked_t = _pick_rows(
                        t_rows,
                        tq,
                        rng=rng,
                        with_replacement=bool(tier.get('with_replacement', False)),
                        use_waterfill=bool(tier.get('waterfill_by_source', True)),
                        source_caps=tier.get('source_caps'),
                        max_per_source_share=tier.get('max_per_source_share'),
                    )
                    for r in picked_t:
                        dom = str(r.get('domain') or (r.get('metadata') or {}).get('taxonomy', {}).get('domain') or 'UNKNOWN')
                        dom_counter[dom] += 1
                grc_rows.extend(picked_t)
                grc_tier_quotas[t_name] = len(picked_t)
            grc_domain_quotas = dict(dom_counter)
        elif domain_shares:
            by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in valid_grc:
                dom = str(r.get('domain') or (r.get('metadata') or {}).get('taxonomy', {}).get('domain') or 'UNKNOWN')
                by_dom[dom].append(r)
            total_grc = quotas['grc_main_total']
            dom_quotas = {d: int(round(total_grc * float(s))) for d, s in domain_shares.items()}
            diff = total_grc - sum(dom_quotas.values())
            if diff != 0:
                largest_d = max(domain_shares, key=lambda d: float(domain_shares[d]))
                dom_quotas[largest_d] += diff
            grc_domain_quotas = dict(dom_quotas)
            for d in sorted(dom_quotas):
                if dom_quotas[d] > 0:
                    grc_rows.extend(
                        _pick_rows(
                            by_dom.get(d, []),
                            dom_quotas[d],
                            rng=rng,
                            with_replacement=bool(grc_cfg.get('with_replacement', False)),
                            use_waterfill=bool(grc_cfg.get('waterfill_by_source', True)),
                        )
                    )
        elif use_domain_balance and dom_bal_cfg is not None:
            grc_rows, grc_domain_quotas = _pick_domain_balanced_rows(
                valid_grc,
                quotas['grc_main_total'],
                rng=rng,
                **dom_bal_cfg,
            )
        else:
            grc_rows = _pick_rows(
                valid_grc,
                quotas['grc_main_total'],
                rng=rng,
                with_replacement=bool(grc_cfg.get('with_replacement', False)),
                use_waterfill=bool(grc_cfg.get('waterfill_by_source', True)),
            )
        grc_rows, aug_stats = _apply_reviewed_grc_augmentations(
            grc_rows,
            qv_path=grc_cfg.get('question_variants_file'),
            qv_rate=float(grc_cfg.get('question_variants_rate', 1.0)),
            vv_path=grc_cfg.get('verbalizer_variants_file'),
            vv_rate=float(grc_cfg.get('verbalizer_variants_rate', 1.0)),
            rng=rng,
        )

    # 2B. GRC Backfill (mined high-purity GRC replacing legacy bridge_grc)
    bf_cfg = slots.get('grc_backfill') or {}
    bf_rows: list[dict[str, Any]] = []
    if quotas['grc_backfill_total'] > 0:
        bf_exc = global_exc | set(bf_cfg.get('exclude_sources') or [])
        raw_bf = _load_slot_rows(
            bf_cfg.get('pools') or [],
            ann_map=ann_map,
            exclude_sources=bf_exc,
            rejected=rejected,
            modality_filter=modality_filter,
        )
        valid_bf = [
            _stamp_routing(
                r,
                training_family='grc',
                joint_component='bridge_grc',
                general_hard_supervised=False,
                hard_threshold=hard_thr,
            )
            for r in raw_bf
            if r.get('kind') != 'multi-choice'
        ]
        valid_bf = _prefilter_length(valid_bf, 'grc_backfill')
        bf_rows = _pick_grc_backfill(
            valid_bf,
            quotas['grc_backfill_total'],
            rng=rng,
            max_yuri_share=float(bf_cfg.get('max_yuri_share', 0.35)),
            max_per_source=int(bf_cfg.get('max_per_source', 1500)),
            with_replacement=bool(bf_cfg.get('with_replacement', False)),
        )

    # 3. Native Multi-Choice (arm10 clean 12 sources, default excludes MOOCCubeX)
    mc_cfg = slots.get('multi_choice') or {}
    mc_rows: list[dict[str, Any]] = []
    if quotas['multi_choice_total'] > 0:
        mc_exc = global_exc | set(DEFAULT_MC_EXCLUDE) | set(mc_cfg.get('exclude_sources') or [])
        raw_mc = _load_slot_rows(
            mc_cfg.get('pools') or [],
            ann_map=ann_map,
            exclude_sources=mc_exc,
            rejected=rejected,
            modality_filter=modality_filter,
        )
        valid_mc = [
            _stamp_routing(
                r,
                training_family='grc',
                joint_component='multi',
                general_hard_supervised=False,
                hard_threshold=hard_thr,
            )
            for r in raw_mc
            if r.get('kind') == 'multi-choice'
        ]
        valid_mc = _prefilter_length(valid_mc, 'multi_choice')
        mc_rows = _pick_rows(
            valid_mc,
            quotas['multi_choice_total'],
            rng=rng,
            with_replacement=bool(mc_cfg.get('with_replacement', False)),
            use_waterfill=bool(mc_cfg.get('waterfill_by_source', True)),
        )

    # 4. Refusal Pairs (atomic (present, missing) units)
    ref_cfg = slots.get('refusal_pairs') or {}
    ref_pairs_selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if quotas['refusal_pairs_total'] > 0:
        ref_exc = global_exc | set(ref_cfg.get('exclude_sources') or [])
        base_pools = list(ref_cfg.get('pools') or [])
        inc_pools = list(ref_cfg.get('incremental_pools') or [])
        prioritize_inc = bool(ref_cfg.get('prioritize_incremental', True)) and any(
            isinstance(e, dict) and e.get('enabled', True) is not False for e in inc_pools
        )

        def _load_pairs(pool_list: list[Any], tag: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
            raw_r = _load_slot_rows(
                pool_list,
                ann_map=ann_map,
                exclude_sources=ref_exc,
                rejected=rejected,
                modality_filter=modality_filter,
            )
            stamped_r = [
                _stamp_routing(
                    r,
                    training_family='grc',
                    joint_component='refusal',
                    general_hard_supervised=False,
                    hard_threshold=hard_thr,
                )
                for r in raw_r
            ]
            kept_r = _prefilter_length(stamped_r, tag)
            return _extract_refusal_pairs(kept_r, rejected=rejected)

        pair_source_caps = {str(k): int(v) for k, v in (ref_cfg.get('source_caps') or {}).items()}
        pair_prefix_caps = {str(k): int(v) for k, v in (ref_cfg.get('source_prefix_caps') or {}).items()}

        def _cap_pairs(
            pairs_in: list[tuple[dict[str, Any], dict[str, Any]]],
            taken_counts: Counter[str],
        ) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any]]]]:
            if not pair_source_caps and not pair_prefix_caps:
                return pairs_in, []
            kept_p: list[tuple[dict[str, Any], dict[str, Any]]] = []
            overflow_p: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for pair in pairs_in:
                src = str(pair[0].get('source_id') or '')
                cap: int | None = pair_source_caps.get(src)
                if cap is None:
                    for pref, p_cap in pair_prefix_caps.items():
                        if src.startswith(pref):
                            cap = p_cap
                            break
                if cap is not None and taken_counts[src] >= cap:
                    overflow_p.append(pair)
                    rejected['refusal_source_capped'] += 1
                else:
                    taken_counts[src] += 1
                    kept_p.append(pair)
            return kept_p, overflow_p

        if prioritize_inc:
            inc_pairs = _load_pairs(inc_pools, 'refusal_pairs_inc')
            base_pairs = _load_pairs(base_pools, 'refusal_pairs')
            rng.shuffle(inc_pairs)
            rng.shuffle(base_pairs)
            seen_pids: set[str] = set()
            dedup_inc: list[tuple[dict[str, Any], dict[str, Any]]] = []
            dedup_base: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for pair in inc_pairs:
                pinfo = (pair[0].get('metadata') or {}).get('shield_jev_abstention') or (pair[0].get('metadata') or {}).get('abstention_v6')
                pid = str(pinfo['pair_id']) if isinstance(pinfo, dict) else str(pair[0]['id'])
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                dedup_inc.append(pair)
            for pair in base_pairs:
                pinfo = (pair[0].get('metadata') or {}).get('shield_jev_abstention') or (pair[0].get('metadata') or {}).get('abstention_v6')
                pid = str(pinfo['pair_id']) if isinstance(pinfo, dict) else str(pair[0]['id'])
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                dedup_base.append(pair)
            taken_src: Counter[str] = Counter(str(p[0].get('source_id') or '') for p in dedup_inc)
            kept_base, overflow_base = _cap_pairs(dedup_base, taken_src)
            all_pairs = dedup_inc + kept_base
            if len(all_pairs) < quotas['refusal_pairs_total'] and overflow_base:
                need = quotas['refusal_pairs_total'] - len(all_pairs)
                rng.shuffle(overflow_base)
                relaxed = overflow_base[:need]
                all_pairs.extend(relaxed)
                rejected['refusal_source_cap_relaxed'] += len(relaxed)
            if not bool(ref_cfg.get('with_replacement', False)) and len(all_pairs) < quotas['refusal_pairs_total']:
                raise ValueError(
                    f'Not enough complete refusal pairs: {len(all_pairs)} < {quotas["refusal_pairs_total"]}'
                )
            if bool(ref_cfg.get('with_replacement', False)):
                ref_pairs_selected = rng.choices(all_pairs, k=quotas['refusal_pairs_total'])
            else:
                ref_pairs_selected = all_pairs[: quotas['refusal_pairs_total']]
        else:
            all_pairs = _load_pairs(base_pools + inc_pools, 'refusal_pairs')
            rng.shuffle(all_pairs)
            kept_p, overflow_p = _cap_pairs(all_pairs, Counter())
            if len(kept_p) < quotas['refusal_pairs_total'] and overflow_p:
                need = quotas['refusal_pairs_total'] - len(kept_p)
                rng.shuffle(overflow_p)
                relaxed = overflow_p[:need]
                kept_p.extend(relaxed)
                rejected['refusal_source_cap_relaxed'] += len(relaxed)
            all_pairs = kept_p
            if not bool(ref_cfg.get('with_replacement', False)) and len(all_pairs) < quotas['refusal_pairs_total']:
                raise ValueError(
                    f'Not enough complete refusal pairs: {len(all_pairs)} < {quotas["refusal_pairs_total"]}'
                )
            if bool(ref_cfg.get('with_replacement', False)):
                ref_pairs_selected = rng.choices(all_pairs, k=quotas['refusal_pairs_total'])
            else:
                ref_pairs_selected = all_pairs[: quotas['refusal_pairs_total']]

    # Combine all selected rows into a single table and compute final exact bytes/lengths.
    all_rows: list[dict[str, Any]] = []

    def _add_rows(items: list[dict[str, Any]]) -> list[int]:
        start = len(all_rows)
        all_rows.extend(items)
        return list(range(start, len(all_rows)))

    spec_idx = _add_rows(spec_rows)
    anc_idx = _add_rows(anc_rows)
    grc_idx = _add_rows(grc_rows)
    bf_idx = _add_rows(bf_rows)
    mc_idx = _add_rows(mc_rows)
    ref_pair_idx: list[tuple[int, int]] = []
    for p_row, m_row in ref_pairs_selected:
        ip = len(all_rows)
        all_rows.append(p_row)
        im = len(all_rows)
        all_rows.append(m_row)
        ref_pair_idx.append((ip, im))

    order_cfg = _parse_order_strategy(params)
    order_stats = {
        'strategy': order_cfg['strategy'],
        'cooldown_fraction': order_cfg['cooldown_fraction'],
        'noise': order_cfg['noise'],
        'slots': {
            'general_specialist': _order_slot_indices(spec_idx, all_rows, order_cfg=order_cfg, slot_name='general_specialist', rng=rng),
            'general_anchor': _order_slot_indices(anc_idx, all_rows, order_cfg=order_cfg, slot_name='general_anchor', rng=rng),
            'grc_main': _order_slot_indices(grc_idx, all_rows, order_cfg=order_cfg, slot_name='grc_main', rng=rng),
            'grc_backfill': _order_slot_indices(bf_idx, all_rows, order_cfg=order_cfg, slot_name='grc_backfill', rng=rng),
            'multi_choice': _order_slot_indices(mc_idx, all_rows, order_cfg=order_cfg, slot_name='multi_choice', rng=rng),
        },
    }
    rng.shuffle(ref_pair_idx)

    raw_lines, lengths = _compute_lengths(
        all_rows,
        length_mode=length_mode,
        tokenizer_path=tokenizer_path,
        workers=workers,
    )

    # Distribute Type-G1 across steps (uniformly by default, or front-loaded when Clean Cooldown is enabled),
    # and top up each step with Type-G2 so every step has EXACTLY general_per_step general rows.
    steps = quotas['steps']
    cooldown_cfg = _parse_mixer_cooldown(params)
    spec_per_step, cooldown_meta = _plan_specialist_per_step(
        steps,
        len(spec_idx),
        quotas['general_per_step'],
        cooldown_cfg,
        rng,
    )

    p_spec = p_anc = p_grc = p_bf = p_mc = p_ref = 0
    logical: list[int] = []
    for st in range(steps):
        n_spec = spec_per_step[st]
        n_anc = quotas['general_per_step'] - n_spec
        step_non_ref = (
            spec_idx[p_spec : p_spec + n_spec]
            + anc_idx[p_anc : p_anc + n_anc]
            + grc_idx[p_grc : p_grc + quotas['grc_main_per_step']]
            + bf_idx[p_bf : p_bf + quotas['grc_backfill_per_step']]
            + mc_idx[p_mc : p_mc + quotas['multi_choice_per_step']]
        )
        p_spec += n_spec
        p_anc += n_anc
        p_grc += quotas['grc_main_per_step']
        p_bf += quotas['grc_backfill_per_step']
        p_mc += quotas['multi_choice_per_step']

        step_ref = ref_pair_idx[p_ref : p_ref + quotas['refusal_pairs_per_step']]
        p_ref += quotas['refusal_pairs_per_step']

        logical.extend(_pair_step_units(step_non_ref, step_ref, all_rows, lengths, rng=rng))

    return _write_indexed_rows(
        out_dir,
        all_rows,
        raw_lines,
        lengths,
        logical,
        quotas=quotas,
        max_length=max_length,
        exact_token_lengths=(length_mode == 'tokenizer'),
        extra_summary={
            'rejected_counts': dict(rejected),
            'augmentation_stats': aug_stats,
            'grc_domain_quotas': grc_domain_quotas,
            'grc_tier_quotas': grc_tier_quotas,
            'cooldown': cooldown_meta,
            'order_strategy': order_stats,
            'seed': seed,
        },
    )


register_plugin(
    PluginSpec(
        stage='mixture',
        name='shield_jev_slotted',
        description=(
            'Step-exact 4-slot Shield-Jev 1.0 mixer (Type-G1/G2 general, GRC main+backfill, clean multi-choice, '
            'even-slot refusal pairs) outputting shield_jev-indexed-rows-v1.'
        ),
        describe=_describe,
        validate=_validate,
        run=_run,
    )
)
