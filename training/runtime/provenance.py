import os
from pathlib import Path
import subprocess

from training.layout import PROJECT_ROOT
from training.data.storage import file_identity
from training.runtime.distributed import sha256


def file_version(path):
    identity = file_identity(path)
    return {key: identity[key] for key in ('bytes', 'mtime_ns')}


def checkout_commit():
    if not (PROJECT_ROOT / '.git').exists():
        return None
    environment = os.environ.copy()
    for name in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR'):
        environment.pop(name, None)
    top = subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', '--show-toplevel'],
                                  text=True, env=environment).strip()
    if Path(top).resolve() != PROJECT_ROOT:
        raise ValueError('Git 工程根目录不同')
    return subprocess.check_output(['git', '-C', str(PROJECT_ROOT), 'rev-parse', '--verify', 'HEAD'],
                                    text=True, env=environment).strip()


def schedule_identity(args, world, implementation):
    identify = file_version if getattr(args, 'file_identity', None) == 'stat' else sha256
    excluded = {'output', 'checkpoint_dir', 'resume', 'stop_after', 'checkpoint_every', 'checkpoint_steps', 'model_cache'}
    config = {key: value for key, value in vars(args).items() if key not in excluded}
    config['data_manifest'] = identify(args.data_manifest)
    model = Path(args.model)
    if model.is_dir():
        config['model'] = {path.name: identify(path) for path in sorted(model.iterdir())
                           if path.is_file() and path.suffix in ('.safetensors', '.json', '.txt', '.jinja')}
        if not any(name.endswith('.safetensors') for name in config['model']):
            raise ValueError('本地模型缺少 safetensors 权重')
    elif len(args.revision) != 40 or any(character not in '0123456789abcdef' for character in args.revision):
        raise ValueError('Hub 模型需要固定的 40 位 revision')
    if args.model_cache:
        if not model.is_dir():
            raise ValueError('模型加载副本需要本地原始模型')
        for name, expected in config['model'].items():
            if identify(Path(args.model_cache) / name) != expected:
                raise ValueError('模型加载副本不同：' + name)
    return {'configuration': config, 'world_size': world,
            'implementation': {name: identify(PROJECT_ROOT / name) for name in implementation}}
