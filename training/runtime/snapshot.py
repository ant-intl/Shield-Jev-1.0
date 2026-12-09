import argparse
import fcntl
from pathlib import Path
import re
import shutil
from stat import S_IMODE
from tempfile import TemporaryDirectory

from training.layout import PROJECT_ROOT


RELEASES = 'releases'
STAMP = '.shield-jev-snapshot'
SOURCE_DIRS = ('clients', 'core', 'environment', 'evaluators', 'jev_pipeline', 'metrics', 'rewards', 'training')


def snapshot_path(project_root, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError(f'源码快照名称无效：{name}')
    return project_root / RELEASES / name


def resolve_snapshot(project_root, name):
    path = snapshot_path(project_root, name)
    if path.is_symlink() or not (path / STAMP).is_file() or (path / STAMP).read_text().strip() != name:
        raise ValueError(f'未找到已发布的源码快照：{path}')
    return path


def publish_snapshot(project_root, name):
    target = snapshot_path(project_root, name)
    target.parent.mkdir(exist_ok=True)
    excluded = shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', '.git', '.venv',
                                      '.env', '.env.*', '*.token', 'hf_token*', 'secrets.json')
    with (target.parent / '.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f'源码快照名称已被使用：{target}')
        with TemporaryDirectory(prefix='.pending-', dir=target.parent) as temporary:
            stage = Path(temporary)
            for directory in SOURCE_DIRS:
                source = project_root / directory
                if source.is_symlink():
                    raise ValueError(f'源码快照目录包含符号链接：{source}')
                shutil.copytree(source, stage / directory, symlinks=True, ignore=excluded)
            entries = list(stage.rglob('*'))
            for path in entries:
                if path.is_symlink():
                    raise ValueError(f'源码快照包含符号链接：{project_root / path.relative_to(stage)}')
            stamp = stage / STAMP
            stamp.write_text(name + '\n')
            for path in [*entries, stamp]:
                path.chmod(S_IMODE(path.stat().st_mode) & ~0o222)
            stage.chmod(0o555)
            stage.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description='发布可供多个远程作业共用的只读源码快照')
    parser.add_argument('name', help='为此次源码发布指定唯一名称')
    arguments = parser.parse_args()
    if PROJECT_ROOT.parent.name == RELEASES and (PROJECT_ROOT / STAMP).is_file():
        parser.error('请从共享工程根目录发布源码快照')
    print(publish_snapshot(PROJECT_ROOT, arguments.name))


if __name__ == '__main__':
    main()
