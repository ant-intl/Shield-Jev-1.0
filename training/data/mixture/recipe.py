import math
from copy import deepcopy
from pathlib import Path

from training.data.storage import read_json
from training.data.catalog import EXCLUDED_GRC_TRAINING_SOURCES


def read_config(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError(f'配置循环继承：{path}')
    config = read_json(path)
    if 'task_type_map' in config:
        config['task_type_map'] = str((path.parent / config['task_type_map']).resolve())
    parent = config.pop('extends', None)
    base = read_config(path.parent / parent, (*parents, path)) if parent else {}
    if base.get('protocol') == 'grc-difficulty-sampling-v1' and config.get('protocol') == 'mixture-v1':
        base = data_recipe(base)
    extras = config.pop('extend_arms', {})
    result = {**base, **config}
    if extras:
        repeated = extras.keys() & result.get('arms', {}).keys()
        if repeated:
            raise ValueError(f'新增实验组与原组重名：{sorted(repeated)}')
        result['arms'] = {**result.get('arms', {}), **extras}
    return result


def check_shares(shares):
    if not shares or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                         for v in shares.values()) or not math.isclose(math.fsum(shares.values()), 1):
        raise ValueError('各组比例必须非负且总和为一')


def change_shares(shares, changes):
    if not changes.keys() <= shares.keys() or any(not math.isfinite(v) or v < 0 for v in changes.values()):
        raise ValueError('调整比例包含未知组或无效数值')
    remaining = shares.keys() - changes.keys()
    mass = math.fsum(shares[key] for key in remaining)
    available = 1 - math.fsum(changes.values())
    if available < -1e-12 or (available > 1e-12 and not mass):
        raise ValueError('剩余比例无法分配')
    result = dict(changes)
    result.update({key: shares[key] * max(0, available) / mass if mass else 0 for key in remaining})
    check_shares(result)
    return result


def validate_group(group):
    if set(group) - {'by', 'shares', 'children'} or group['by'] not in ('domain', 'task_type', 'difficulty', 'source'):
        raise ValueError('未知的分组维度或字段')
    check_shares(group['shares'])
    for key, child in group.get('children', {}).items():
        if key not in group['shares']:
            raise ValueError(f'子组没有对应的父组：{key}')
        validate_group(child)


def expand_arms(config):
    definitions = config['arms']
    resolved = {}

    def resolve(name, parents):
        if name in resolved:
            return resolved[name]
        if name in parents or name not in definitions:
            raise ValueError(f'实验组父级缺失或循环继承：{name}')
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError(f'实验组名称无效：{name}')
        delta = dict(definitions[name])
        parent = delta.pop('parent', None)
        arm = deepcopy(resolve(parent, (*parents, name)) if parent else config.get('base', {}))
        edits = delta.pop('adjust', [])
        added = set(delta.pop('add_sources', []))
        removed = set(delta.pop('remove_sources', []))
        arm.update(delta)
        if added & removed or added & EXCLUDED_GRC_TRAINING_SOURCES:
            raise ValueError('来源增减冲突或尝试加入已排除的 GLEIF')
        if 'sources' in arm:
            arm['sources'] = sorted((set(arm['sources']) | added) - removed)
        elif added - set(arm.get('exclude', [])):
            raise ValueError('增加来源需要显式指定基础来源集合')
        arm['exclude'] = sorted((set(arm.get('exclude', [])) - added) | removed | EXCLUDED_GRC_TRAINING_SOURCES)
        for edit in edits:
            group = arm['group']
            for key in edit.get('path', []):
                group = group['children'][key]
            if set(edit) - {'path', 'shares', 'set', 'children'} or ('shares' in edit and 'set' in edit):
                raise ValueError('分组改动字段无效')
            if 'shares' in edit:
                group['shares'] = edit['shares']
            if 'set' in edit:
                group['shares'] = change_shares(group['shares'], edit['set'])
            children = group.setdefault('children', {})
            for key, child in edit.get('children', {}).items():
                if child is None:
                    del children[key]
                else:
                    children[key] = child
        if 'group' in arm:
            validate_group(arm['group'])
        if set(arm) - {'sources', 'exclude', 'group', 'with_replacement', 'weights', 'source_adjustment', 'band_proportions'}:
            raise ValueError(f'实验组包含未知字段：{name}')
        resolved[name] = arm
        return arm

    for name in definitions:
        resolve(name, ())
    if not resolved:
        raise ValueError('配方缺少实验组')
    return resolved


def data_recipe(config):
    if config['protocol'] == 'grc-difficulty-sampling-v1':
        training = config['training']
        config = {**{key: config[key] for key in ('manifest', 'model', 'seed', 'data_dir', 'annotation',
                  'annotation_summary', 'sampling')}, 'protocol': 'mixture-v1',
                  'budget': training['steps'] * training['global_batch'], 'max_length': training['max_length'],
                  'arms': {name: {key: value for key, value in arm.items() if key != 'device'}
                           for name, arm in config['arms'].items()}}
    if config['protocol'] != 'mixture-v1':
        raise ValueError('未知的数据配比协议')
    allowed = {'protocol', 'manifest', 'model', 'seed', 'data_dir', 'budget', 'max_length', 'sampling',
               'annotation', 'annotation_summary', 'evaluation_manifest', 'task_type_map', 'task_family',
               'task_families', 'arms', 'base', 'parents', 'replay_from'}
    if config.keys() - allowed:
        raise ValueError(f'未知的数据配比字段：{sorted(config.keys() - allowed)}')
    result = dict(config)
    for key in ('budget', 'max_length'):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f'{key} 必须为正整数')
    # 在展开继承前转换定额配方，使新增实验组可以沿用原组再叠加维度。
    definitions = {}
    for name, spec in config['arms'].items():
        arm = dict(spec)
        if 'band_proportions' in arm:
            shares = arm.pop('band_proportions')
            if (len(shares) != 4 or config['sampling']['with_replacement'] or 'weights' in arm
                    or arm.pop('source_adjustment', False) or 'group' in arm):
                raise ValueError('原有难度配额无效')
            arm['group'] = {'by': 'difficulty', 'shares': {str(i): value for i, value in enumerate(shares)}}
        definitions[name] = arm
    result['parents'] = {**config.get('parents', {}),
                         **{name: spec['parent'] for name, spec in definitions.items() if 'parent' in spec}}
    result['arms'] = expand_arms({**config, 'arms': definitions})
    result.pop('base', None)
    for arm in result['arms'].values():
        if 'weights' in arm:
            if 'group' in arm or 'with_replacement' in arm:
                raise ValueError('原有难度协议与通用分组字段不能同时使用')
            policy = result['sampling']
            if (not policy['with_replacement'] or len(arm['weights']) != 4
                  or any(not math.isfinite(w) or w <= 0 for w in arm['weights'])):
                raise ValueError('原有难度权重无效')
        elif 'source_adjustment' in arm or type(arm.get('with_replacement', False)) is not bool:
            raise ValueError('通用抽样方式无效')
    return result
