"""Compose base probability metrics with selectable calibration metrics."""

import math
from numbers import Integral

from .metrics import (
    softmax, sigmoid,
    adaptive_calibration_error, area_under_risk_coverage,
    classwise_calibration_error, correctness_auroc, evaluate_probabilities,
    excess_area_under_risk_coverage, expected_calibration_error,
    maximum_calibration_error, positive_calibration_error,
)

VALIDATION_METRICS = (
    "accuracy", "expected_accuracy", "ece", "mce", "ace",
    "classwise_ece", "pce", "brier", "expected_brier", "nll",
    "correctness_auroc", "aurc", "e_aurc", "coverage",
)


def benchmark_calibration(predictions, n_bins=15):
    """Hard single-label top-label ECE for saved benchmark predictions.

    Errors, generation-only answers and non-singleton labels are excluded with
    explicit counts. Malformed distributions fail closed. Accuracy retains the
    evaluator's original denominator; calibration only covers eligible answers.
    No temperature is fitted here: these are the checkpoint's saved probabilities.
    """
    if not isinstance(n_bins, Integral) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    bins = [[0, 0.0, 0.0] for _ in range(n_bins)]
    excluded = dict(error=0, no_probabilities=0, non_single_label=0)
    observations = []
    total = 0
    for row in predictions:
        total += 1
        if row.get("error") is not None:
            excluded["error"] += 1
            continue
        probabilities = row.get("probabilities", {})
        if not probabilities:
            excluded["no_probabilities"] += 1
            continue
        label = row["label"]
        if len(label) != 1:
            excluded["non_single_label"] += 1
            continue
        values = list(probabilities.values())
        if (len(values) < 2 or any(not math.isfinite(p) or p < 0 or p > 1 for p in values)
                or not math.isclose(sum(values), 1.0, rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError("Invalid benchmark probability distribution")
        choice = row["choice"]
        confidence = max(values)
        if choice not in probabilities or probabilities[choice] != confidence:
            raise ValueError("Benchmark choice is not a maximum-probability candidate")
        if label[0] not in probabilities:
            raise ValueError("Benchmark gold label is outside the candidate set")
        correct = float(choice == label[0])
        if bool(row["correct"]) != bool(correct):
            raise ValueError("Saved correctness disagrees with the single gold label")
        observations.append((confidence, correct))
        bucket = bins[min(int(confidence * n_bins), n_bins - 1)]
        bucket[0] += 1
        bucket[1] += confidence
        bucket[2] += correct
    count = len(observations)
    return {
        "ece": expected_calibration_error(observations, n_bins) if count else None,
        "ece_count": count,
        "ece_bins": n_bins,
        "ece_coverage": count / total if total else 0.0,
        "ece_excluded": excluded,
        "ece_bin_stats": [
            {"lower": i / n_bins, "upper": (i + 1) / n_bins, "count": n,
             "confidence": confidence / n if n else None,
             "accuracy": correct / n if n else None}
            for i, (n, confidence, correct) in enumerate(bins)
        ],
    }


# 选择性指标聚合：只计算 selected 中声明的指标，返回同名键。
# 基础项复用 evaluate_probabilities；ECE/MCE/ACE/PCE/AUROC/AURC 按需计算。
# 输入 targets/probabilities 均为逐样本类别分布，指标方向见 metrics.py。
def evaluate_selected(targets, probabilities, selected, n_bins=15):
    selected = tuple(dict.fromkeys(selected))
    unknown = set(selected) - set(VALIDATION_METRICS)
    if unknown:
        raise ValueError("Unknown validation metrics: " + ", ".join(sorted(unknown)))
    observations, hard = [], []
    for target, probability in zip(targets, probabilities):
        prediction = max(range(len(probability)), key=probability.__getitem__)
        row = (probability[prediction], float(target[prediction]))
        observations.append(row)
        if max(target) == 1.0:
            hard.append((row[0], int(row[1] == 1.0)))

    base = evaluate_probabilities(targets, probabilities, n_bins=n_bins)
    result = {name: base[name] for name in selected if name in base}
    functions = {
        "ece": lambda: expected_calibration_error(observations, n_bins),
        "mce": lambda: maximum_calibration_error(observations, n_bins),
        "ace": lambda: adaptive_calibration_error(observations, n_bins),
        "classwise_ece": lambda: classwise_calibration_error(targets, probabilities, n_bins),
        "pce": lambda: positive_calibration_error(observations, n_bins),
        "correctness_auroc": lambda: correctness_auroc(hard),
        "aurc": lambda: area_under_risk_coverage(hard),
        "e_aurc": lambda: excess_area_under_risk_coverage(hard),
    }
    for name in selected:
        if name in functions:
            result[name] = functions[name]()
    if set(selected) & {"ece", "mce", "ace", "classwise_ece", "pce"}:
        result["calibration_bins"] = n_bins
    return result


# 全量指标聚合：evaluate_all = evaluate_selected(..., VALIDATION_METRICS)。
# 用于需要完整评测套件的离线报告。
def evaluate_all(targets, probabilities, n_bins=15):
    return evaluate_selected(targets, probabilities, VALIDATION_METRICS, n_bins)


def decision_probabilities(logits, kind, temperature=1.0):
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError('Temperature must be finite and positive')
    if kind != 'multi-choice':
        return softmax(logits, temperature)
    values = [float(value) / temperature for value in logits]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError('Finite nonempty logits required')
    return [sigmoid(value) for value in values]


def evaluate_decisions(rows, probabilities, selected, n_bins=15):
    """Evaluate categorical and independent-label records without mixing them.

    Existing selected metric names describe only the categorical subset.
    Multi-choice metrics are namespaced under multi_choice and use each
    record's threshold (default 0.5); all-zero targets stay valid empty sets.
    Counts make each denominator explicit, including mixed validation files.
    """
    from .metrics import _distribution, _target_distribution
    from .multilabel import evaluate_multi_choice

    rows, probabilities = list(rows), list(probabilities)
    if len(rows) != len(probabilities) or not rows:
        raise ValueError("Rows and probabilities must have equal nonzero length")
    selected = tuple(dict.fromkeys(selected))
    unknown = set(selected) - set(VALIDATION_METRICS)
    if unknown:
        raise ValueError("Unknown validation metrics: " + ", ".join(sorted(unknown)))
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    targets, categorical, multi_rows, multi_probabilities = [], [], [], []
    for row, values in zip(rows, probabilities):
        kind = row["kind"]
        if kind == "multi-choice":
            multi_rows.append(row)
            multi_probabilities.append(values)
        elif kind in ("choice", "score", "noul"):
            values = _distribution(values)
            targets.append(_target_distribution(row["target"], len(values)))
            categorical.append(values)
        else:
            raise ValueError("Unsupported decision kind: " + str(kind))

    result = (evaluate_selected(targets, categorical, selected, n_bins)
              if targets else {name: None for name in selected})
    result.update({
        "count": len(rows), "categorical_count": len(targets),
        "hard_count": sum(max(target) == 1.0 for target in targets),
        "multi_choice_count": len(multi_rows),
    })
    if multi_rows:
        result["multi_choice"] = evaluate_multi_choice(multi_rows, multi_probabilities, n_bins)
    return result
