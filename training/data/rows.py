from pathlib import Path
import random

from core.records import iter_records


def read_rows(paths, limit, seed, balanced=False):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rows = []
    for path in map(Path, paths):
        expected_split = path.stem
        role = 'train' if expected_split in ('train', 'training') else 'calibration' if expected_split == 'calibration' else 'evaluation'
        current = list(iter_records(path, source=str(path), split=expected_split, role=role))
        if any(row['split'] != expected_split for row in current):
            raise ValueError(f'{path} 中的记录划分必须为 {expected_split}')
        rows.extend(current)
    random.Random(seed).shuffle(rows)
    if balanced:
        buckets = {}
        for row in rows:
            buckets.setdefault((row['source'], row['kind']), []).append(row)
        rows = []
        while any(buckets.values()):
            for bucket in buckets.values():
                if bucket:
                    rows.append(bucket.pop())
    return rows[:limit] if limit else rows
