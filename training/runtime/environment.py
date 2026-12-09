from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

from training.runtime.experiment_paths import experiment_output

STAGE_RECEIPT = '.shield-jev-stage.json'
_HELD_LOCKS = set()
_HELD_LOCKS_GUARD = threading.Lock()


def _local_cache_root(fallback_root=None):
    for key in ('SHIELD_JEV_LOCAL_COMPILER_CACHE', 'SHIELD_JEV_CACHE_ROOT'):
        value = os.environ.get(key)
        if value:
            return Path(value).expanduser().resolve()
    default_local = Path('/var/cache/shield-jev')
    if default_local.exists() or os.access(default_local.parent, os.W_OK):
        return default_local
    if fallback_root is not None:
        return experiment_output(os.environ.get('SHIELD_JEV_RUNTIME_CACHE_ROOT', str(fallback_root))) / 'runtime'
    return Path(os.environ.get('TMPDIR', '/tmp')).expanduser().resolve() / 'shield-jev-cache'


def _require_local_disk_if_supported(path):
    if shutil.which('findmnt') is None:
        return
    from evaluators.modelhub_download import require_local_disk
    require_local_disk(path)


def runtime_environment(root, gpu=None):
    root = experiment_output(root)
    namespace = 'shared' if gpu is None else str(gpu)
    cache = _local_cache_root(root)
    _require_local_disk_if_supported(cache)
    temporary = cache / 'temporary' / namespace
    result = os.environ.copy()
    directories = {
        'TMPDIR': temporary,
        'TRITON_CACHE_DIR': cache / 'triton',
        'TORCHINDUCTOR_CACHE_DIR': cache / 'inductor',
        'TORCH_EXTENSIONS_DIR': cache / 'extensions',
        'CUDA_CACHE_PATH': cache / 'cuda',
        'HF_HOME': cache / 'huggingface',
        'TORCH_HOME': cache / 'torch',
    }
    for name, directory in directories.items():
        directory.mkdir(parents=True, exist_ok=True)
        result[name] = str(directory)
    result.update(
        OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '1'),
        PYTHONUNBUFFERED='1',
        TOKENIZERS_PARALLELISM=os.environ.get('TOKENIZERS_PARALLELISM', 'false'),
        TORCHINDUCTOR_COMPILE_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8'),
        HF_DEACTIVATE_ASYNC_LOAD=os.environ.get('HF_DEACTIVATE_ASYNC_LOAD', '1'),
        HF_HUB_OFFLINE=os.environ.get('HF_HUB_OFFLINE', '1'),
        TRANSFORMERS_OFFLINE=os.environ.get('TRANSFORMERS_OFFLINE', '1'),
        HF_DATASETS_OFFLINE=os.environ.get('HF_DATASETS_OFFLINE', '1'),
    )
    if gpu is not None:
        result['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return result


def _directory_manifest(root):
    root = Path(root)
    files = {}
    for path in sorted(root.rglob('*')):
        if path.name == STAGE_RECEIPT:
            continue
        if path.is_file():
            files[str(path.relative_to(root))] = path.stat().st_size
    if not files:
        raise ValueError(f'模型目录为空：{root}')
    return files


def stage_local_model(source, target):
    source = Path(source).resolve(strict=True)
    target = Path(target).expanduser()
    if source == target.resolve() if target.exists() else False:
        return target
    _require_local_disk_if_supported(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f'.{target.name}.stage.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected_files = _directory_manifest(source)
        expected = {'source': str(source), 'files': expected_files}
        receipt = target / STAGE_RECEIPT
        if target.is_dir() and receipt.is_file():
            try:
                if json.loads(receipt.read_text()) == expected and _directory_manifest(target) == expected_files:
                    return target
            except (json.JSONDecodeError, ValueError, OSError):
                pass
        if target.is_dir() and not receipt.is_file():
            try:
                if _directory_manifest(target) == expected_files:
                    receipt.write_text(json.dumps(expected, sort_keys=True) + '\n')
                    return target
            except (ValueError, OSError):
                pass
        if target.exists() or target.is_symlink():
            if target.is_symlink() or target.is_file():
                target.unlink()
            else:
                shutil.rmtree(target)
        total_bytes = sum(expected_files.values())
        started = time.monotonic()
        print(json.dumps({
            'event': 'stage_local_model_begin', 'source': str(source), 'target': str(target),
            'files': len(expected_files), 'bytes': total_bytes,
        }, ensure_ascii=False), flush=True)
        with TemporaryDirectory(prefix=f'.{target.name}.', dir=target.parent) as temporary:
            staged = Path(temporary) / 'model'
            if shutil.which('rsync') is not None:
                staged.mkdir(parents=True, exist_ok=True)
                subprocess.run(['rsync', '-a', '--copy-links', f'{source}/', f'{staged}/'], check=True)
            else:
                shutil.copytree(source, staged)
            actual_files = _directory_manifest(staged)
            if actual_files != expected_files:
                raise ValueError(f'本地模型拷贝后文件清单不一致：{source} -> {target}')
            (staged / STAGE_RECEIPT).write_text(json.dumps(expected, sort_keys=True) + '\n')
            staged.rename(target)
        print(json.dumps({
            'event': 'stage_local_model_complete', 'target': str(target),
            'bytes': total_bytes, 'elapsed_seconds': round(time.monotonic() - started, 2),
        }, ensure_ascii=False), flush=True)
    return target


@contextmanager
def model_load_lock(name='model-load'):
    if os.environ.get('SHIELD_JEV_DISABLE_MODEL_LOAD_LOCK') == '1':
        yield
        return
    custom = os.environ.get('JEV_EVAL_MODEL_LOAD_LOCK')
    if custom:
        lock_path = Path(custom)
    else:
        lock_path = _local_cache_root() / 'locks' / f'{name}.lock'
    lock_path = lock_path.expanduser().resolve()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _HELD_LOCKS_GUARD:
        if lock_path in _HELD_LOCKS:
            yield
            return
        _HELD_LOCKS.add(lock_path)
    started = time.monotonic()
    try:
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            waited = round(time.monotonic() - started, 2)
            if waited >= 0.5:
                print(json.dumps({'event': 'model_load_lock_acquired', 'lock': str(lock_path),
                                  'pid': os.getpid(), 'waited_seconds': waited}, ensure_ascii=False), flush=True)
            yield
    finally:
        with _HELD_LOCKS_GUARD:
            _HELD_LOCKS.discard(lock_path)
