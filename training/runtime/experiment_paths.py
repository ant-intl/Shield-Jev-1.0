import os
from pathlib import Path

from ..layout import EXPERIMENTS, SHARED_PROJECTS


def _experiment_roots():
    roots = []
    for project in SHARED_PROJECTS:
        for base in (project, project.resolve()):
            root = base / 'experiments'
            if root not in roots:
                roots.append(root)
    return roots


def _relative_to_experiments(candidate):
    for root in _experiment_roots():
        if candidate.is_relative_to(root):
            return candidate.relative_to(root), root
    return None, None


def _select_experiments_root(preferred_roots=()):
    available = [project for project in SHARED_PROJECTS if project.is_dir()]
    if not available:
        raise FileNotFoundError(f'共享工程目录不可用：{SHARED_PROJECTS[0]}')
    selected = None
    for preferred in preferred_roots:
        if preferred is None:
            continue
        for project in available:
            if preferred in (project / 'experiments', project.resolve() / 'experiments'):
                selected = project / 'experiments'
                break
        if selected is not None:
            break
    root = selected if selected is not None else available[0] / 'experiments'
    if root.is_symlink():
        raise ValueError(f'实验根目录不能是符号链接：{root}')
    return root.resolve()


def experiment_output(value):
    path = Path(value).expanduser()
    local = os.environ.get('SHIELD_JEV_LOCAL_EXPERIMENT_ROOT')
    if local:
        root = Path(local).resolve()
        path = (root / path).resolve()
        if path == root or not path.is_relative_to(root):
            raise ValueError(f'实验产物必须写入 {root} 下的具体实验目录：{path}')
        return path

    relative = None
    path_root = None
    if path.is_absolute():
        relative, path_root = _relative_to_experiments(path)
        if relative is None:
            raise ValueError(f'实验产物必须写入 {EXPERIMENTS} 下的具体实验目录：{path}')

    scope_env = os.environ.get('SHIELD_JEV_EXPERIMENT_DIR')
    scope_relative = None
    scope_root = None
    if scope_env:
        scope_candidate = Path(scope_env).expanduser()
        if scope_candidate.is_absolute():
            scope_relative, scope_root = _relative_to_experiments(scope_candidate)
            if scope_relative is None:
                scope_relative, scope_root = _relative_to_experiments(scope_candidate.resolve())

    root = _select_experiments_root((scope_root, path_root))
    if scope_env:
        if scope_relative is None:
            raise ValueError(f'作业实验目录必须位于 {root} 下：{Path(scope_env).expanduser().resolve()}')
        scope = (root / scope_relative).resolve()
        if scope == root or not scope.is_relative_to(root):
            raise ValueError(f'作业实验目录必须位于 {root} 下：{scope}')
    else:
        scope = root

    resolved = (root / relative if path.is_absolute() else scope / path).resolve()
    if resolved == root or not resolved.is_relative_to(scope):
        raise ValueError(f'实验产物必须写入 {scope} 下的具体实验目录：{resolved}')
    return resolved
