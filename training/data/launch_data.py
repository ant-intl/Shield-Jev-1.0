from itertools import islice
import os
from pathlib import Path

from core.records import canonical_record, iter_records, validate_record


def read_cases(path, limit):
    if limit == 0:
        return []
    if limit < -1:
        raise ValueError('Row limit must be nonnegative or -1 (all)')
    path = Path(path)
    split = path.stem if path.stem in ('train', 'training', 'validation', 'calibration', 'dev', 'test', 'ood') else None
    rows = iter_records(path, source=str(path.parent), split=split)
    return list(rows if limit == -1 else islice(rows, limit))


def normalize_case(row, path, evaluation=False):
    path = Path(path)
    split = path.stem if path.stem in ('train', 'training', 'validation', 'calibration', 'dev', 'test', 'ood') else None
    return canonical_record(row, source=str(path.parent), split=split,
                            role='evaluation' if evaluation else None)


def load_launch_data(args):
    train, calibration, validation, counts = [], [], {}, {}
    if len(args.train_data) == 1 and Path(args.train_data[0]).suffix == '.json':
        import json
        import torch.distributed as dist
        from training.data.indexed_rows import IndexedRows, cache_files
        manifest_path = Path(args.train_data[0])
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('schema') != 'shield_jev-indexed-rows-v1':
            raise ValueError('Unsupported indexed training manifest')
        cache = getattr(args, 'local_data_cache', None)
        if cache:
            distributed = dist.is_initialized()
            rank = dist.get_rank() if distributed else 0
            local_rank = int(os.environ.get('LOCAL_RANK', rank)) if distributed else 0
            error = None
            if local_rank == 0:
                try:
                    cache_files(manifest_path, cache)
                except Exception as exc:
                    error = f'rank {rank}: {type(exc).__name__}: {exc}'
            errors = [error]
            if distributed:
                errors = [None] * dist.get_world_size()
                dist.all_gather_object(errors, error)
            failures = [message for message in errors if message]
            if failures:
                raise RuntimeError('Local training cache preparation failed: ' + ' | '.join(failures))
        train = IndexedRows(manifest_path, split='train', cache_dir=cache)
        counts[str(manifest_path)] = len(train)
        if not args.valid_data and (not dist.is_initialized() or dist.get_rank() == 0):
            split = manifest.get('splits', {}).get('validation', {})
            if split.get('rows', 0):
                validation_rows = IndexedRows(manifest_path, split='validation', cache_dir=cache)
                try:
                    validation[str(manifest_path) + ':validation'] = list(validation_rows)
                finally:
                    validation_rows.close()
        for raw in (args.valid_data or []):
            path = Path(raw)
            rows = [normalize_case(r, path, evaluation=True) for r in read_cases(path, args.validation_rows)]
            if not rows:
                raise ValueError(f'{path}: empty validation file')
            validation[str(path)] = rows
        return train, calibration, validation, counts
    for raw in args.train_data:
        path = Path(raw)
        if path.is_dir():
            candidates = [path / name for name in ('train.jsonl', 'training.jsonl') if (path / name).is_file()]
            if len(candidates) != 1:
                raise ValueError(f'{path}: expected exactly one train.jsonl or training.jsonl')
            path = candidates[0]
        rows = [normalize_case(r, path) for r in read_cases(path, args.train_rows)]
        for row in rows:
            validate_record(row, role='train', location=str(path) + '/' + str(row['id']))
        if not rows:
            raise ValueError(f'{path}: empty training file')
        train.extend(rows)
        counts[str(path)] = len(rows)
        cal = path.parent / 'calibration.jsonl'
        if cal.is_file():
            calibration.extend(validate_record(normalize_case(r, cal), role='calibration', location=str(cal))
                               for r in read_cases(cal, args.calibration_rows))
    for raw in (args.valid_data or []):
        path = Path(raw)
        rows = [normalize_case(r, path, evaluation=True) for r in read_cases(path, args.validation_rows)]
        if not rows:
            raise ValueError(f'{path}: empty validation file')
        validation[str(path)] = rows
    return train, calibration, validation, counts
