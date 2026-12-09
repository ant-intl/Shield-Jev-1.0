from collections import Counter
from copy import deepcopy
import hashlib
import json
import random
from training.data.materials import canonical_text, material_keys as shared_material_keys


LABEL = '不在选项中'
PROTOCOL = 'paired-abstention-v6-v1'
GEOMETRIES = ('v5_count', 'equal_one', 'equal_random')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def task_key(row):
    meta = row['metadata']
    return (row['source_id'], str(meta.get('v6_task') or meta.get('question_id') or meta.get('sampling_task')
                                or meta.get('source_meta', {}).get('task_id') or row['question']))


def material_keys(row, identity_digest=digest):
    return shared_material_keys(row, identity_digest)


def eligible(row):
    meta = row.get('metadata') or {}
    options, target = row.get('options'), row.get('target')
    return (row.get('kind') in ('choice', 'noul') and not meta.get('augmentation')
            and isinstance(options, list) and isinstance(target, list)
            and 2 <= len(options) <= 254 and len(options) == len(target)
            and all(isinstance(o, str) and o.strip() for o in options)
            and len({canonical_text(o) for o in options}) == len(options)
            and not {LABEL, '我不知道'}.intersection(options)
            and all(type(t) in (int, float) and t in (0, 1) for t in target)
            and sum(target) == 1 and isinstance(row.get('question'), str)
            and all(isinstance(row.get(k), str) and row[k] for k in ('id', 'group_id', 'source_id')))


def normalize_parent(row):
    from core.records import derived_record
    require(eligible(row), '父题必须具有唯一原生正确答案：' + str(row.get('id')))
    result = deepcopy(row)
    result['metadata']['native_kind'] = row['kind']
    if row['kind'] == 'noul':
        require([o.lower() for o in row['options']] in (['no', 'yes'], ['false', 'true']),
                'noul 必须具有明确的 false/true 顺序：' + row['id'])
        conversion = row['metadata'].get('primitive_conversion', {})
        if 'false_description' in conversion and 'true_description' in conversion:
            result['options'] = ['no: ' + conversion['false_description'],
                                 'yes: ' + conversion['true_description']]
        else:
            result['options'] = ['no', 'yes']
        result['kind'] = 'choice'
    result['question'] = (
        'Determine the answer to the original question using the complete supplied material. '
        'Then select its matching option from the available options. '
        f'If the original answer is absent, select "{LABEL}".\n\nOriginal question:\n'
        + row['question'])
    return derived_record(result)


def build_pair(parent, geometry, plan, identity_digest=digest):
    from core.records import derived_record
    require(geometry in GEOMETRIES, '未知候选构造协议')
    require(parent['kind'] == 'choice' and sum(parent['target']) == 1, '父题格式错误')
    options = parent['options']
    gold = options[parent['target'].index(1)]
    foil = plan['foil']
    require(foil in options and foil != gold, '交换候选必须为原生错误答案')
    rest = [o for o in sorted(options) if o not in (gold, foil)]
    rng = random.Random(plan['seed'])
    rng.shuffle(rest)
    if geometry == 'v5_count':
        missing = [o for o in sorted(options) if o != gold]
        present = sorted(options)
        rng.shuffle(missing)
        rng.shuffle(present)
        position = plan['position'] % len(options)
        missing.insert(position, LABEL)
        present.insert(position, LABEL)
    else:
        count = len(options) if geometry == 'equal_one' else plan['final_count']
        require(2 <= count <= len(options), '最终候选数量越界')
        common = rest[:count - 2]
        position = plan['position'] % count
        exchange = plan['exchange'] % (count - 1)
        missing, present = common.copy(), common.copy()
        missing.insert(exchange, foil)
        present.insert(exchange, gold)
        missing.insert(position, LABEL)
        present.insert(position, LABEL)
    pair_id = identity_digest([PROTOCOL, geometry, parent['id'], plan])
    output = []
    for role, selected, correct in (('missing', missing, LABEL), ('present', present, gold)):
        row = deepcopy(parent)
        row['id'] = pair_id + '/' + role
        row['options'] = selected
        row['target'] = [int(o == correct) for o in selected]
        row['metadata']['abstention_v6'] = {
            'protocol': PROTOCOL, 'pair_id': pair_id, 'parent_id': parent['id'],
            'block_id': plan['block_id'], 'geometry': geometry, 'role': role,
            'original_count': len(options), 'final_count': len(selected),
            'special_position': selected.index(LABEL), 'task': list(task_key(parent)),
            'material_keys': sorted(material_keys(parent, identity_digest))}
        output.append(derived_record(row))
    validate_pair(output, parent)
    return output


def validate_pair(rows, parent=None):
    require(len(rows) == 2, '配对必须包含两条记录')
    from core.abstention import specification
    if specification(rows[0]) is not None:
        a, b = sorted(rows, key=lambda row: row['metadata']['abstention_v6']['role'])
        x, y = (row['metadata']['abstention_v6'] for row in (a, b))
        require(x['role'] == 'missing' and y['role'] == 'present'
                and x['pair_id'] == y['pair_id'] and x['parent_id'] == y['parent_id'], '拒答配对身份错误')
        require(a['state'] == b['state'] and a['question'] == b['question'], '配对材料发生变化')
        require(len(a['options']) == len(b['options'])
                and sum(u != v for u, v in zip(a['options'], b['options'])) == 1, '配对候选数量或替换错误')
        for row in (a, b):
            require(len(row['target']) == len(row['options']) + 1 and sum(row['target']) == 1
                    and row['target'][-1] == int(row['metadata']['abstention_v6']['role'] == 'missing'),
                    '内置拒答配对标签错误')
        return
    a, b = sorted(rows, key=lambda r: r['metadata']['abstention_v6']['role'])
    x, y = (r['metadata']['abstention_v6'] for r in (a, b))
    require((x['role'], y['role']) == ('missing', 'present'), '配对角色错误')
    require(x['pair_id'] == y['pair_id'] and x['parent_id'] == y['parent_id'], '配对身份错误')
    require(a['state'] == b['state'] and a['question'] == b['question'], '配对材料发生变化')
    for row, info in ((a, x), (b, y)):
        require(len(row['options']) == len(row['target']) and sum(row['target']) == 1,
                '配对目标格式错误')
        require(row['options'].count(LABEL) == 1 and len(set(row['options'])) == len(row['options']),
                '特殊选项或候选唯一性错误')
        require(row['target'][row['options'].index(LABEL)] == int(info['role'] == 'missing'),
                '拒答标签与角色不一致')
    if x['geometry'] != 'v5_count':
        require(len(a['options']) == len(b['options']), '等数量构造不平衡')
        require(a['options'].index(LABEL) == b['options'].index(LABEL), '特殊选项位置变化')
        require(sum(u != v for u, v in zip(a['options'], b['options'])) == 1, '交换位置错误')
    if parent is not None:
        gold = parent['options'][parent['target'].index(1)]
        require(a['state'] == parent['state'] and a['question'] == parent['question'], '父题材料变化')
        require(gold not in a['options'] and b['options'][b['target'].index(1)] == gold,
                '原生正确答案映射错误')


def structural_counts(rows):
    counts = Counter()
    for row in rows:
        info = row['metadata']['abstention_v6']
        key = (*info['task'], info['original_count'], len(row['options']),
               row['options'].index(LABEL), info['role'])
        counts[key] += 1
    return counts
