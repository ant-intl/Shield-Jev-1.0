import math


PROTOCOL = 'builtin-abstention-v1'
SPECIAL_MODES = ('special-phrase', 'special-single', 'special-native')
INTERNAL_MODES = ('builtin', 'virtual-token', *SPECIAL_MODES)
EMBEDDING_MODES = ('virtual-token', *SPECIAL_MODES)
MODES = ('legacy', 'explicit', 'fixed-text', *INTERNAL_MODES)
SYMBOL = '<ABSTAIN>'
LABEL = '不在选项中'
SPECIAL_LABEL = '<|abstain|>'
SPECIAL_PHRASE = ('<|abstain_0|>', '<|abstain_1|>')
SYSTEM = (
    'Apply the original question to the complete supplied material. '
    'Select the matching available candidate. If the original answer is absent '
    'from the available candidates, abstain using the designated abstention decision. '
    'Return only the decision.'
)


def specification(row):
    value = row.get('metadata', {}).get('abstention')
    if value is None:
        return None
    if value.get('protocol') != PROTOCOL or row['kind'] != 'choice':
        raise ValueError('内置拒答记录的协议或任务类型错误')
    position = value['position']
    if type(position) is not int or not 0 <= position <= len(row['options']):
        raise ValueError('拒答文本插入位置越界')
    return value


def output_size(row):
    return len(row['options']) + int(specification(row) is not None)


def refusal_index(row):
    return len(row['options']) if specification(row) is not None else None


def permute_business(row, order):
    count = refusal_index(row)
    if count is None or sorted(order) != list(range(count)):
        raise ValueError('业务候选重排要求独立拒答通道和完整候选排列')
    return {**row, 'options': [row['options'][index] for index in order],
            'target': [row['target'][index] for index in order] + [row['target'][count]]}


def visible_positions(row, mode):
    if mode not in MODES[1:]:
        raise ValueError('拒答读出模式错误')
    info = specification(row)
    position = len(row['options']) if info is None else info['position']
    indices = list(range(len(row['options'])))
    if mode not in INTERNAL_MODES:
        indices = [index + int(index >= position) for index in indices]
    return indices, position


def validate_scores(values, size):
    if len(values) != size or any(not math.isfinite(float(value)) for value in values):
        raise ValueError('决策分数数量错误或存在非有限值')


def answered(scores, threshold=0.):
    validate_scores(scores, len(scores))
    if len(scores) < 2 or not math.isfinite(threshold):
        raise ValueError('拒答决策要求业务候选及有限阈值')
    selected = max(range(len(scores) - 1), key=scores.__getitem__)
    return selected if scores[selected] - scores[-1] > threshold else None
