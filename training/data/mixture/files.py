from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from training.data.storage import MERGED_ROOT, data_path, file_identity, read_json


@contextmanager
def publication(destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.' + destination.name + '-') as temporary:
        stage = Path(temporary) / 'data'
        stage.mkdir()
        yield stage
        stage.rename(destination)


def write_rows(path, rows):
    count = 0
    with path.open('xb') as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode())
            count += 1
    return {**file_identity(path), 'rows': count}


def frozen_evaluation(path):
    path = data_path(path, MERGED_ROOT)
    manifest = read_json(path)
    splits = {}
    for split in ('validation', 'evaluation'):
        specs = manifest['shared'][split] if 'shared' in manifest else manifest[split]
        if isinstance(specs, dict):
            specs = [specs]
        splits[split] = []
        for item in specs:
            filename = data_path(path.parent / item['path'], MERGED_ROOT)
            identity = checked_identity(filename, item)
            splits[split].append({**item, **identity})
    return splits


def checked_identity(path, spec):
    identity = file_identity(path)
    if any(spec[k] != identity[k] for k in ('bytes', 'mtime_ns') if k in spec):
        raise ValueError(f'冻结文件发生变化：{path}')
    return identity
