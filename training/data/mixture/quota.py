import math


def allocate(weights, total, lower=None, upper=None):
    keys = sorted(weights)
    mass = math.fsum(weights.values())
    if total < 0 or mass <= 0 or any(not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError('配额权重或总量无效')
    expected = {k: total * weights[k] / mass for k in keys}
    lower = {k: 0 for k in keys} if lower is None else lower
    upper = {k: total for k in keys} if upper is None else upper
    if any(lower[k] > upper[k] for k in keys) or not sum(lower.values()) <= total <= sum(upper.values()):
        raise ValueError('整数配额上下限无法满足总量')
    counts = {k: min(upper[k], max(lower[k], math.floor(expected[k]))) for k in keys}
    while sum(counts.values()) < total:
        k = max((k for k in keys if counts[k] < upper[k]), key=lambda k: (expected[k] - counts[k], k))
        counts[k] += 1
    while sum(counts.values()) > total:
        k = max((k for k in keys if counts[k] > lower[k]), key=lambda k: (counts[k] - expected[k], k))
        counts[k] -= 1
    return counts
