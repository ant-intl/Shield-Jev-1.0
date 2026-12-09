import math


def log_distribution(logits):
    values = [float(value) for value in logits]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError('候选 logits 必须为有限数值')
    maximum = max(values)
    normalizer = math.log(math.fsum(math.exp(value - maximum) for value in values))
    return [value - maximum - normalizer for value in values]


def measure(record, logits):
    kind, target = record['kind'], record['target']
    if len(logits) != len(record['answer_keys']):
        raise ValueError('候选数量与 logits 数量不同')
    if kind == 'multi-choice':
        if len(target) != len(logits) or any(value not in (0, 1) for value in target):
            raise ValueError('多选监督必须逐候选提供原始二元标签')
        if any(not math.isfinite(value) for value in logits):
            raise ValueError('多选 logits 出现非有限数值')
        losses = [math.log1p(math.exp(-abs(z))) + max(-z if y else z, 0)
                  for z, y in zip(logits, target, strict=True)]
        probabilities = [math.exp(-math.log1p(math.exp(-abs(z))) - max(-z, 0)) for z in logits]
        selected = [int(z >= 0) for z in logits]
        return {'nll': math.fsum(losses) / len(losses), 'nll_sum': math.fsum(losses),
                'candidate_nll': losses, 'probabilities': probabilities,
                'correct': selected == target, 'supervision': 'independent_binary'}
    logs = log_distribution(logits)
    probabilities = [math.exp(value) for value in logs]
    selected = max(range(len(logits)), key=logits.__getitem__)
    if target is None:
        positions = [index for index, key in enumerate(record['answer_keys']) if key in record['labels']]
        if not positions or len(positions) != len(set(record['labels'])):
            raise ValueError('可接受答案集合与原始候选不同')
        maximum = max(logs[index] for index in positions)
        nll = -(maximum + math.log(math.fsum(math.exp(logs[index] - maximum) for index in positions)))
        return {'nll': nll, 'gold_probability': math.exp(-nll), 'log_probabilities': logs,
                'probabilities': probabilities, 'correct': selected in positions,
                'supervision': 'acceptable_label_set'}
    if (len(target) != len(logits) or any(not math.isfinite(value) or not 0 <= value <= 1 for value in target)
            or not math.isclose(math.fsum(target), 1, abs_tol=1e-8)):
        raise ValueError('原始分类监督必须是完整的概率分布')
    nll = -math.fsum(y * value for y, value in zip(target, logs, strict=True))
    hard = max(target) == 1
    return {'nll': nll, 'gold_probability': probabilities[target.index(1)] if hard else None,
            'log_probabilities': logs, 'probabilities': probabilities,
            'correct': bool(target[selected] == 1) if hard else None,
            'supervision': 'hard_categorical' if hard else 'soft_categorical'}
