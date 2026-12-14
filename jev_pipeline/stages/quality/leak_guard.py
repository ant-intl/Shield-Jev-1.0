"""Q2 anti-leakage barrier: blake2b-64 exact index across ALL_GRC + GENERAL + domain benchmark suites."""


from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

from ...io_utils import iter_jsonl, write_json_atomic, write_jsonl_atomic
from ...registry import PluginSpec, register_plugin
from ...schemas.records import build_quality_annotation

_WS_RE = re.compile(r'\s+')


def normalize_text(value: Any) -> str:
    if value is None:
        return ''
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = unicodedata.normalize('NFKC', value).strip().lower()
    return _WS_RE.sub(' ', text)


def hash64(text: str) -> str:
    return hashlib.blake2b(text.encode('utf-8'), digest_size=8).hexdigest()


def extract_fingerprints(row: dict[str, Any]) -> dict[str, str]:
    state_norm = normalize_text(row.get('state'))
    q_norm = normalize_text(row.get('question'))
    opts_norm = normalize_text(row.get('options'))
    qa_norm = f'{q_norm}\n{opts_norm}'
    full_norm = f'{state_norm}\n{qa_norm}'
    fps: dict[str, str] = {'full': hash64(full_norm)}
    if len(state_norm) >= 40:
        fps['state'] = hash64(state_norm)
    if len(qa_norm) >= 32:
        fps['qa'] = hash64(qa_norm)
    if row.get('id'):
        fps['id'] = str(row['id'])
    if row.get('group_id'):
        fps['gid'] = str(row['group_id'])
    return fps


def _iter_benchmark_rows(path: Path):
    if path.suffix == '.jsonl':
        yield from iter_jsonl(path)
    elif path.suffix == '.json':
        raw = path.read_text(encoding='utf-8').lstrip()
        if not raw:
            return
        if raw[0] == '[':
            data = json.loads(raw)
            for item in data:
                if isinstance(item, dict):
                    yield item
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            yield from iter_jsonl(path)
            return
        if isinstance(data, dict):
            for key in ('data', 'records', 'items', 'examples'):
                if isinstance(data.get(key), list):
                    for item in data[key]:
                        if isinstance(item, dict):
                            yield item
                    break


_SKIP_DIR_NAMES = frozenset({'images', 'image', 'imgs', 'img', 'pics', 'pictures', '__pycache__', '.git'})


def _walk_benchmark_files(root: Path, *, max_depth: int = 3) -> list[Path]:
    found: list[Path] = []
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        depth = len(cur.parts) - base_depth
        dirnames[:] = sorted(
            d for d in dirnames
            if depth < max_depth and d.lower() not in _SKIP_DIR_NAMES and not d.startswith('.')
        )
        for fn in sorted(filenames):
            if fn.endswith(('.jsonl', '.json')) and fn != 'manifest.json' and not fn.startswith('.'):
                found.append(cur / fn)
    return found


def build_exclusion_index(benchmark_paths: list[str | Path]) -> dict[str, Any]:
    buckets: dict[str, set[str]] = {'full': set(), 'state': set(), 'qa': set(), 'id': set(), 'gid': set()}
    files_scanned: list[str] = []
    rows_scanned = 0

    for raw in benchmark_paths:
        p = Path(raw)
        targets = [p] if p.is_file() else _walk_benchmark_files(p, max_depth=3)
        for f in targets:
            files_scanned.append(str(f))
            for row in _iter_benchmark_rows(f):
                if 'question' not in row and 'state' not in row:
                    continue
                rows_scanned += 1
                fps = extract_fingerprints(row)
                for k, v in fps.items():
                    buckets[k].add(v)

    return {
        'protocol': 'jev-leak-index-v1',
        'files_scanned': len(files_scanned),
        'rows_scanned': rows_scanned,
        'counts': {k: len(v) for k, v in buckets.items()},
        'hashes': {k: sorted(v) for k, v in buckets.items()},
    }


def check_row_leak(row: dict[str, Any], index_sets: dict[str, set[str]], *, check_id: bool = False) -> list[str]:
    fps = extract_fingerprints(row)
    hits: list[str] = []
    for key in ('full', 'state', 'qa'):
        if key in fps and fps[key] in index_sets.get(key, set()):
            hits.append(f'exact_{key}')
    if check_id:
        for key in ('id', 'gid'):
            if key in fps and fps[key] in index_sets.get(key, set()):
                hits.append(f'exact_{key}')
    return hits


def _describe(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        'benchmark_paths': params.get('benchmark_paths', []),
        'index_path': params.get('index_path'),
        'input_jsonl': params.get('input_jsonl'),
        'output_annotations_jsonl': params.get('output_annotations_jsonl'),
    }


def _validate(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if not params.get('benchmark_paths') and not params.get('index_path'):
        raise ValueError('quality/leak_guard requires benchmark_paths or prebuilt index_path')
    if params.get('input_jsonl') and not Path(params['input_jsonl']).is_file():
        raise FileNotFoundError(f'input_jsonl not found: {params["input_jsonl"]}')
    return {'valid': True}


def _run(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    _validate(params, ctx)
    index_path = Path(params['index_path']) if params.get('index_path') else None

    if params.get('benchmark_paths') and (params.get('rebuild_index', True) or not (index_path and index_path.is_file())):
        index = build_exclusion_index(params['benchmark_paths'])
        if index_path is not None:
            write_json_atomic(index_path, index)
    elif index_path is not None and index_path.is_file():
        index = json.loads(index_path.read_text(encoding='utf-8'))
    else:
        raise ValueError('Cannot build or load exclusion index')

    result: dict[str, Any] = {
        'plugin': 'quality/leak_guard',
        'index_path': str(index_path) if index_path else None,
        'index_counts': index['counts'],
        'benchmark_rows_indexed': index['rows_scanned'],
    }

    check_targets: list[tuple[str, str | None]] = []
    if params.get('input_jsonl'):
        check_targets.append((params['input_jsonl'], params.get('output_annotations_jsonl')))
    for item in params.get('inputs') or []:
        check_targets.append((item['input_jsonl'], item.get('output_annotations_jsonl')))

    if check_targets:
        index_sets = {k: set(v) for k, v in index['hashes'].items()}
        check_id = bool(params.get('check_id', False))
        per_input = []
        total_checked = 0
        total_leaked = 0
        for inp_path, out_ann in check_targets:
            annotations: list[dict[str, Any]] = []
            leaked_count = 0
            for row in iter_jsonl(inp_path):
                hits = check_row_leak(row, index_sets, check_id=check_id)
                is_leak = bool(hits)
                if is_leak:
                    leaked_count += 1
                annotations.append(
                    build_quality_annotation(
                        source_id=str(row.get('source_id', 'unknown')),
                        record_id=str(row.get('id', '')),
                        q1_valid=True,
                        q1_issues=hits,
                        q2_leak_exact=is_leak,
                        quadrant='Q3_dirty_or_ambiguous_label' if is_leak else 'Q1_clean_clean',
                        admitted=not is_leak,
                    )
                )
            ann_info = write_jsonl_atomic(out_ann, annotations) if out_ann else None
            total_checked += len(annotations)
            total_leaked += leaked_count
            per_input.append({
                'input_jsonl': str(inp_path),
                'checked_rows': len(annotations),
                'leaked_rows': leaked_count,
                'clean_rows': len(annotations) - leaked_count,
                'annotations_output': ann_info,
            })
        if len(per_input) == 1:
            result['annotations_output'] = per_input[0]['annotations_output']
        result['checked_rows'] = total_checked
        result['leaked_rows'] = total_leaked
        result['clean_rows'] = total_checked - total_leaked
        result['per_input'] = per_input

    return result


register_plugin(
    PluginSpec(
        stage='quality',
        name='leak_guard',
        description='Q2 anti-leakage barrier indexing ALL_GRC + GENERAL + domain benchmark suites (blake2b-64).',
        describe=_describe,
        validate=_validate,
        run=_run,
    )
)
