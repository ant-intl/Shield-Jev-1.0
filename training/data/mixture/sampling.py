import json
import zlib
from collections import Counter

import numpy as np

from .quota import allocate


def dimensions(group):
    if not group:
        return set()
    result = {group['by']}
    for key, child in group.get('children', {}).items():
        if group['shares'][key] > 0:
            result.update(dimensions(child))
    return result


def band_indices(scores, cuts):
    if len(cuts) != 3 or not 1 > cuts[0] > cuts[1] > cuts[2] > 0:
        raise ValueError('难度区间必须有三个递减的概率边界')
    return np.searchsorted(-np.asarray(cuts), -np.exp(-np.asarray(scores)), side='left')


def leaf_quotas(group, budget, path=()):
    if not group:
        return {path: budget}
    result = {}
    for key, count in allocate(group['shares'], budget).items():
        result.update(leaf_quotas(group.get('children', {}).get(key), count, (*path, (group['by'], key))))
    return result


def group_path(group, labels):
    path = []
    while group:
        dimension = group['by']
        value = labels[dimension]
        if value is None:
            raise ValueError(f'样本缺少 {dimension} 标注')
        if value not in group['shares']:
            return None
        if not group['shares'][value] and value in group.get('children', {}):
            return None
        path.append((dimension, value))
        group = group.get('children', {}).get(value)
    return tuple(path)


def eligible(arm, source):
    return source not in arm['exclude'] and ('sources' not in arm or source in arm['sources'])


def grouped_schedule(columns, arm, budget, seed, *, preview=False):
    group = arm.get('group')
    quotas = leaf_quotas(group, budget)
    pools = {path: [] for path in quotas}
    for idx, source in enumerate(columns['source']):
        if eligible(arm, source):
            labels = {key: column[idx] for key, column in columns.items()}
            path = group_path(group, labels)
            if path is not None:
                pools[path].append(idx)
    selected, audit = [], []
    replacement = arm.get('with_replacement', False)
    for path, count in quotas.items():
        pool = pools[path]
        shortage = count if not pool else 0 if replacement else max(0, count - len(pool))
        audit.append({'group': path, 'population': len(pool), 'draws': count, 'shortfall': shortage})
        if count and (not pool or (not replacement and count > len(pool))):
            if preview:
                continue
            raise ValueError(f'{path} 配额 {count}，可用样本 {len(pool)}')
        if count and not preview:
            # 使用维度和取值生成固定的随机序列，其他组的增删不会改变本组选数。
            if len(path) == 1 and path[0][0] == 'difficulty':
                code = int(path[0][1])
            else:
                code = zlib.crc32(json.dumps(path, ensure_ascii=False).encode())
            rng = np.random.default_rng(np.random.SeedSequence([seed, code]))
            positions = rng.choice(len(pool), count, replace=True) if replacement else rng.permutation(len(pool))[:count]
            selected.extend(pool[pos] for pos in positions)
    np.random.default_rng(seed).shuffle(selected)
    return selected, audit


def check_draws(recipe, arm, references, order, receipt):
    budget = recipe['budget']
    if len(order) != budget or any(type(i) is not int or not 0 <= i < len(references) for i in order):
        raise ValueError('训练日程数量或索引无效')
    rows = [references[i] for i in order]
    counts = Counter(row['source'] for row in rows)
    if any(not eligible(arm, source) for source in counts):
        raise ValueError('训练日程包含配方排除的来源')
    replacement = recipe['sampling']['with_replacement'] if 'weights' in arm else arm.get('with_replacement', False)
    if not replacement and len(set(order)) != budget:
        raise ValueError('无放回训练日程存在重复样本')
    if 'weights' in arm:
        strata = receipt['strata']
        actual = Counter()
        for row in rows:
            code = str(row['stratum'])
            band = int(np.searchsorted(strata[code]['cuts'], row['score'], side='right'))
            actual[code, band] += 1
        expected = {(code, band): count for code, audit in strata.items()
                    for band, count in enumerate(audit['selected_bands'])}
        if actual != Counter(expected):
            raise ValueError('分层加权采样的实际各档次数与回执不同')
    else:
        group = arm.get('group')
        if 'difficulty' in dimensions(group):
            bands = band_indices([row['score'] for row in rows], recipe['sampling']['probability_cuts'])
            rows = [{**row, 'difficulty': str(band)} for row, band in zip(rows, bands, strict=True)]
        if Counter(group_path(group, row) for row in rows) != Counter(leaf_quotas(group, budget)):
            raise ValueError('抽样分组数量与配方不同')
    if counts != Counter(receipt['source_counts']):
        raise ValueError('实际来源数量与回执不同')
    return counts
