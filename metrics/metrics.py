"""Decision metrics and calibration, with no training-library dependency.

Binary (Noul) rows use [P(false), P(true)]. Rows may have different class
counts. Calibration must be fitted on the calibration split, never test data.
"""

import math
from numbers import Integral
from typing import Sequence, Union


Target = Union[int, Sequence[float]]

# Sigmoid：σ(x)=1/(1+exp(-x))，把二元 logit 映射到 [0,1] 概率。
# 输入为实数，输出越接近 1 表示正类概率越高。

def sigmoid(value: float) -> float:
    """Numerically stable binary probability."""
    if math.isnan(value):
        raise ValueError("sigmoid input must not be NaN")
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


# Softmax：p_k=exp(z_k/T)/Σ_j exp(z_j/T)，T>0 为温度。
# 输出为类别概率分布；T 墠大时分布更平滑。
def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Stable softmax; -inf is allowed for masked classes."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not logits or any(math.isnan(x) or x == math.inf for x in logits):
        raise ValueError("logits must be nonempty and contain no NaN or +inf")
    maximum = max(logits)
    if maximum == -math.inf:
        raise ValueError("at least one logit must be finite")
    weights = [math.exp((value - maximum) / temperature) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]

# 概率归一化：p'_k=p_k/Σ_j p_j，并验证非负、有限且总和约为 1。
# 这是内部输入校验函数，不代表独立评测指标。

def _distribution(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not result or any(not math.isfinite(x) or x < 0 for x in result):
        raise ValueError("probabilities must be nonempty, finite and nonnegative")
    total = sum(result)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("probabilities must sum to one")
    return [value / total for value in result]


# 目标分布转换：整数标签 y 转成 one-hot；软标签按总和归一化。
# 输出 q 满足 q_k≥0 且 Σ_k q_k=1。
def _target_distribution(target: Target, count: int) -> list[float]:
    if isinstance(target, Integral):
        if target < 0 or target >= count:
            raise ValueError("target class is outside the candidate set")
        return [float(index == target) for index in range(count)]
    result = _distribution(target)
    if len(result) != count:
        raise ValueError("target and probability class counts differ")
    return result


# 置信度分布归一化：p'_k=p_k/Σp；全零输入退化为均匀分布 1/K。
# 用于兼容外部未归一化置信度。
def _confidence_distribution(probs: Sequence[float]) -> list[float]:
    # Match the official adapter's handling of unnormalized and zero-total input.
    values = [float(value) for value in probs]
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("confidence inputs must be finite and nonnegative")
    total = sum(values)
    return [value / total for value in values] if total else [1.0 / len(values)] * len(values)


# Choice 置信度（越大越确定）：C=(max(p)-1/K)/(1-1/K)。
# 均匀分布为 0，单点分布为 1。
def choice_confidence_from_max(maximum, count: int):
    if count < 1:
        raise ValueError('候选数量必须为正数')
    if count == 1:
        return maximum * 0 + 1
    uniform = 1.0 / count
    return (maximum - uniform) / (1.0 - uniform)


def choice_confidence(probs: Sequence[float]) -> float:
    """Official system-one-adapter formula, not calibrated correctness.

    Reference commit: adffc2eab300a4fa3c0e92252d4ffd6ceaa53700.
    """
    probabilities = _confidence_distribution(probs)
    return choice_confidence_from_max(max(probabilities), len(probabilities))


# Score 置信度（越大越集中）：C=max(0,1-E_p|i-mode|/D_uniform)。
# 以众数为中心衡量有序概率质量的集中程度。
def score_confidence(probs: Sequence[float]) -> float:
    """Official adapter's concentration around the first modal ordinal level."""
    probabilities = _confidence_distribution(probs)
    count = len(probabilities)
    if count == 1:
        return 1.0
    mode = max(range(count), key=probabilities.__getitem__)
    distance = sum(prob * abs(index - mode) for index, prob in enumerate(probabilities))
    center = (count - 1) / 2
    uniform_deviation = sum(abs(index - center) for index in range(count)) / count
    return max(0.0, 1.0 - distance / uniform_deviation)


# 综合概率评测：Accuracy↑、Expected Accuracy↑、NLL↓、Brier↓、ECE↓。
# NLL=-mean Σy log p；Brier=mean Σ(p-y)^2；
# ECE=Σ_b |B_b|/N·|acc(B_b)-conf(B_b)|；
# coverage 给出置信度阈值下的覆盖率和选择性风险。
def evaluate_probabilities(
    targets: Sequence[Target],
    probs: Sequence[Sequence[float]],
    *,
    n_bins: int = 15,
    thresholds: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99),
) -> dict:
    """Evaluate hard labels and soft target distributions without fake labels.

    `accuracy` uses only integer or exactly one-hot targets; it is None when
    none exist. `expected_accuracy` uses target mass at the predicted class.
    `brier` is sum-of-squares distance to the target distribution. The separate
    `expected_brier` is expected one-hot Brier loss under soft target outcomes.
    NLL floors probabilities at 1e-15. Multiclass ECE is top-label ECE using
    equal-width bins and expected correctness for soft targets. Coverage uses
    max probability, not either TypeSafe confidence formula.
    """
    if len(targets) != len(probs) or not targets:
        raise ValueError("targets and probabilities must have equal nonzero length")
    if not isinstance(n_bins, Integral) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")
    if any(not math.isfinite(t) or not 0 <= t <= 1 for t in thresholds):
        raise ValueError("coverage thresholds must be in [0, 1]")
    bins = [[0, 0.0, 0.0] for _ in range(n_bins)]
    observations = []
    nll = brier = expected_brier = 0.0
    for target, row in zip(targets, probs):
        probability = _distribution(row)
        truth = _target_distribution(target, len(probability))
        prediction = max(range(len(probability)), key=probability.__getitem__)
        confidence = probability[prediction]
        expected_correct = truth[prediction]
        hard = max(truth) == 1.0
        observations.append((confidence, expected_correct, hard))
        nll -= sum(q * math.log(max(p, 1e-15)) for q, p in zip(truth, probability))
        squared_distance = sum((p - q) ** 2 for p, q in zip(probability, truth))
        brier += squared_distance
        expected_brier += squared_distance + 1.0 - sum(q * q for q in truth)
        bucket = bins[min(int(confidence * n_bins), n_bins - 1)]
        bucket[0] += 1
        bucket[1] += confidence
        bucket[2] += expected_correct

    # 覆盖率摘要：coverage=|S|/N，risk=1-mean(correctness in S)。
    # hard accuracy 只统计 one-hot 目标，expected accuracy 支持软标签。
    def summarize(rows: list) -> dict:
        selected = len(rows)
        hard_rows = [correct for _, correct, hard in rows if hard]
        expected_accuracy = sum(row[1] for row in rows) / selected if selected else None
        return {
            "selected": selected,
            "coverage": selected / len(observations),
            "accuracy": sum(hard_rows) / len(hard_rows) if hard_rows else None,
            "expected_accuracy": expected_accuracy,
            "expected_risk": 1.0 - expected_accuracy if selected else None,
        }

    overall = summarize(observations)
    return {
        "count": len(observations),
        "hard_count": sum(row[2] for row in observations),
        "accuracy": overall["accuracy"],
        "expected_accuracy": overall["expected_accuracy"],
        "nll": nll / len(observations),
        "brier": brier / len(observations),
        "expected_brier": expected_brier / len(observations),
        "multiclass_ece": sum(abs(confidence - correct) for _, confidence, correct in bins) / len(observations),
        "ece_bins": n_bins,
        "coverage": [
            {"threshold": threshold, **summarize([row for row in observations if row[0] >= threshold])}
            for threshold in thresholds
        ],
    }

# ECE（期望校准误差，越小越好）：
# ECE = Σ_b (|B_b| / N) · |acc(B_b) - conf(B_b)|。
def expected_calibration_error(observations, n_bins=15):
    bins = [[] for _ in range(n_bins)]
    for confidence, correct in observations:
        bins[min(int(confidence * n_bins), n_bins - 1)].append((confidence, correct))
    return sum(len(rows) * abs(sum(x for x, _ in rows) / len(rows) -
                               sum(y for _, y in rows) / len(rows))
               for rows in bins if rows) / len(observations)


# MCE（最大校准误差，越小越好）：
# MCE = max_b |acc(B_b) - conf(B_b)|。
def maximum_calibration_error(observations, n_bins=15):
    bins = [[] for _ in range(n_bins)]
    for confidence, correct in observations:
        bins[min(int(confidence * n_bins), n_bins - 1)].append((confidence, correct))
    return max(abs(sum(x for x, _ in rows) / len(rows) -
                   sum(y for _, y in rows) / len(rows))
               for rows in bins if rows)


# ACE（自适应校准误差，越小越好）：
# ACE = Σ_b (|B_b| / N) · |acc(B_b) - conf(B_b)|，B_b 为等频分箱。
def adaptive_calibration_error(observations, n_bins=15):
    ordered = sorted(observations)
    size = max(1, math.ceil(len(ordered) / n_bins))
    bins = [ordered[i:i + size] for i in range(0, len(ordered), size)]
    return sum(len(rows) * abs(sum(x for x, _ in rows) / len(rows) -
                               sum(y for _, y in rows) / len(rows))
               for rows in bins) / len(observations)


# Classwise-ECE（逐类别校准误差，越小越好）：
# cwECE = (1/K) Σ_k Σ_b (|B_bk|/N)·|freq_k(B_bk)-conf_k(B_bk)|。
def classwise_calibration_error(targets, probabilities, n_bins=15):
    count = max(len(row) for row in probabilities)
    errors = []
    for index in range(count):
        rows = [(prob[index], target[index]) for target, prob in zip(targets, probabilities)
                if index < len(prob)]
        errors.append(expected_calibration_error(rows, n_bins))
    return sum(errors) / len(errors)


# PCE（正向/过度自信校准误差，越小越好）：
# PCE = Σ_b (|B_b|/N)·max(conf(B_b)-acc(B_b), 0)。
def positive_calibration_error(observations, n_bins=15):
    bins = [[] for _ in range(n_bins)]
    for confidence, correct in observations:
        bins[min(int(confidence * n_bins), n_bins - 1)].append((confidence, correct))
    return sum(len(rows) * max(sum(x for x, _ in rows) / len(rows) -
                               sum(y for _, y in rows) / len(rows), 0.0)
               for rows in bins if rows) / len(observations)


# AUROC（置信度区分正确/错误预测的排序能力，越大越好）：
# AUROC = [Σ 正例秩 - P(P+1)/2] / (P·N)，相同分数使用平均秩。
def correctness_auroc(observations):
    positives = sum(label for _, label in observations)
    negatives = len(observations) - positives
    if not positives or not negatives:
        return None
    ranked = sorted(observations)
    rank_sum = 0.0
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and ranked[end][0] == ranked[start][0]:
            end += 1
        rank_sum += ((start + 1 + end) / 2) * sum(y for _, y in ranked[start:end])
        start = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


# AURC（风险-覆盖率曲线面积，越小越好）：
# AURC = (1/N) Σ_k [Σ_{i≤k}(1-correct_i)] / k，按置信度降序排列。
def area_under_risk_coverage(observations):
    errors = total = 0.0
    for coverage, (_, correct) in enumerate(
            sorted(observations, key=lambda row: row[0], reverse=True), 1):
        errors += 1 - correct
        total += errors / coverage
    return total / len(observations) if observations else None


# E-AURC（超额风险-覆盖率面积，越小越好）：
# E-AURC = AURC(model) - AURC(oracle)，oracle 将正确样本排在错误样本之前。
def excess_area_under_risk_coverage(observations):
    actual = area_under_risk_coverage(observations)
    oracle = area_under_risk_coverage([(correct, correct) for _, correct in observations])
    return actual - oracle if actual is not None else None

# 温度拟合：T*=argmin_{T∈[Tmin,Tmax]} -mean Σ_k y_k log softmax(z/T)_k。
# T 只改变概率校准，不改变 logits 的 argmax；目标 NLL 越小越好。
# 实现使用对数温度网格加黄金分割细化。
def fit_temperature(
    logits: Sequence[Sequence[float]],
    targets: Sequence[Target],
    *,
    min_temperature: float = 0.05,
    max_temperature: float = 20.0,
    grid_size: int = 25,
    refine_steps: int = 24,
) -> float:
    """Fit one positive temperature by calibration-set cross entropy.

    Pure Python log-spaced grid followed by golden-section refinement. Inputs
    are validated once, and target-weighted logits are precomputed. Fit once
    on the calibration split, freeze the returned float, and use it on test.
    """
    if len(logits) != len(targets) or not logits:
        raise ValueError("logits and targets must have equal nonzero length")
    if not (math.isfinite(min_temperature) and math.isfinite(max_temperature)
            and 0 < min_temperature < max_temperature):
        raise ValueError("temperature bounds must be finite, positive and ordered")
    if not isinstance(grid_size, Integral) or grid_size < 3 or not isinstance(refine_steps, Integral) or refine_steps < 0:
        raise ValueError("grid_size must be >= 3 and refine_steps must be >= 0")
    prepared = []
    for row, target in zip(logits, targets):
        if not row or any(not math.isfinite(value) for value in row):
            raise ValueError("calibration logits must be nonempty and finite")
        truth = _target_distribution(target, len(row))
        maximum = max(row)
        shifted = [value - maximum for value in row]
        prepared.append((shifted, sum(q * value for q, value in zip(truth, shifted))))

    # 温度优化目标（越小越好）：NLL(log T)=-mean Σy log softmax(z/exp(log T))。
    # 使用平移后的 logits 避免指数溢出。
    def loss(log_temperature: float) -> float:
        inverse = math.exp(-log_temperature)
        return sum(
            math.log(sum(math.exp(value * inverse) for value in row)) - expected * inverse
            for row, expected in prepared
        ) / len(prepared)

    lower, upper = math.log(min_temperature), math.log(max_temperature)
    grid = [lower + index * (upper - lower) / (grid_size - 1) for index in range(grid_size)]
    if lower <= 0 <= upper:
        grid = sorted(set(grid + [0.0]))
    losses = [loss(point) for point in grid]
    best = min(range(len(grid)), key=lambda index: (losses[index], abs(grid[index])))
    candidates = [(losses[best], grid[best])]
    left, right = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    ratio = (math.sqrt(5) - 1) / 2
    first, second = right - ratio * (right - left), left + ratio * (right - left)
    first_loss, second_loss = loss(first), loss(second)
    for _ in range(refine_steps):
        if first_loss < second_loss:
            right, second, second_loss = second, first, first_loss
            first = right - ratio * (right - left)
            first_loss = loss(first)
        else:
            left, first, first_loss = first, second, second_loss
            second = left + ratio * (right - left)
            second_loss = loss(second)
    candidates.extend([(first_loss, first), (second_loss, second)])
    return math.exp(min(candidates, key=lambda candidate: (candidate[0], abs(candidate[1])))[1])
