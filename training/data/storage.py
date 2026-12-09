from pathlib import Path
import json
import os
import subprocess

from ..layout import align_nas_prefix, same_nas_path


def _default_nas_root():
    for prefix in (Path(os.environ.get('JEV_WORKSPACE_ROOT', './workspace')),):
        if prefix.is_dir():
            return prefix
    return Path(os.environ.get('JEV_WORKSPACE_ROOT', './workspace'))


_NAS_ROOT = _default_nas_root()
DATA_ROOT = Path(os.environ.get('SHIELD_JEV_DATA_ROOT', str(_NAS_ROOT / 'investigation_llm/data/jev'))).expanduser().absolute()
MERGED_ROOT = Path(os.environ.get('SHIELD_JEV_MERGED_ROOT', str(_NAS_ROOT / 'investigation_llm/data/jev_merge'))).expanduser().absolute()
BENCHMARK_ROOT = Path(os.environ.get('SHIELD_JEV_BENCHMARK_ROOT', str(_NAS_ROOT / 'investigation_llm/benchmark'))).expanduser().absolute()
NAS_SOURCE = os.environ.get('SHIELD_JEV_NAS_SOURCE', '')
NAS_MOUNT_PREFIX = os.environ.get('SHIELD_JEV_NAS_MOUNT_PREFIX', '')


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending')
    with pending.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def data_path(value, root, *, existing=True):
    path, root = Path(value).expanduser(), Path(root).expanduser().absolute()
    if not path.is_absolute():
        raise ValueError('数据路径必须位于 ' + str(root) + '：' + str(path))
    path = align_nas_prefix(path, root)
    if not path.is_relative_to(root):
        raise ValueError('数据路径必须位于 ' + str(root) + '：' + str(path))
    resolved_root = root.resolve(strict=False)
    if not same_nas_path(root, resolved_root):
        raise ValueError('数据路径或软链接超出正式目录：' + str(path))
    resolved = path.resolve(strict=existing)
    if not resolved.is_relative_to(resolved_root):
        raise ValueError('数据路径或软链接超出正式目录：' + str(path))
    return resolved


def source_data_path(value, *, existing=True):
    return data_path(value, DATA_ROOT, existing=existing)


def benchmark_data_path(value, *, existing=True):
    return data_path(value, BENCHMARK_ROOT, existing=existing)


def preparation_input(value):
    path = Path(value).expanduser()
    aligned = align_nas_prefix(path, BENCHMARK_ROOT) if path.is_absolute() else path
    root = BENCHMARK_ROOT if aligned.is_relative_to(BENCHMARK_ROOT) else DATA_ROOT
    return data_path(path, root)


def file_identity(value):
    path = Path(value)
    stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def require_grm_nas(value):
    if not NAS_SOURCE or not NAS_MOUNT_PREFIX or not str(Path(value).absolute()).startswith(NAS_MOUNT_PREFIX):
        return
    anchor = Path(value).resolve()
    while not anchor.exists():
        anchor = anchor.parent
    sources = subprocess.check_output(
        ['findmnt', '-n', '-T', str(anchor), '-o', 'SOURCE'], text=True
    ).splitlines()
    if not sources or any(not source.startswith(NAS_SOURCE) for source in sources):
        raise ValueError('派生数据目录必须挂载指定共享存储：' + str(anchor))


def merged_data_directory(value, *, root=MERGED_ROOT):
    path, root = Path(value).expanduser(), Path(root).expanduser().absolute()
    if not path.is_absolute():
        raise ValueError('派生数据必须使用 data/jev_merge 下的绝对路径')
    path = align_nas_prefix(path, root)
    resolved_root = root.resolve(strict=True)
    if not same_nas_path(root, resolved_root):
        raise ValueError('派生数据必须保存到 ' + str(root) + '/<配方或实验名>')
    resolved = path.resolve()
    if resolved == resolved_root or not resolved.is_relative_to(resolved_root):
        raise ValueError('派生数据必须保存到 ' + str(root) + '/<配方或实验名>')
    require_grm_nas(resolved)
    return resolved
