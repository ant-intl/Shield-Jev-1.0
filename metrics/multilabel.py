from collections import Counter, defaultdict


class MultilabelCounts:
    def __init__(self):
        self.labels = defaultdict(Counter)

    def add(self, row):
        for key, probability, gold in zip(row['answer_keys'], row['probabilities'], row['target'], strict=True):
            selected = probability >= row['threshold']
            counts = self.labels[(row['source_id'], key)]
            counts['tp'] += int(selected and gold == 1)
            counts['fp'] += int(selected and gold == 0)
            counts['fn'] += int(not selected and gold == 1)
            counts['candidates'] += 1

    def merge(self, other):
        for key, counts in other.labels.items():
            self.labels[key].update(counts)
        return self

    def result(self):
        sources = defaultdict(dict)
        for (source, key), counts in sorted(self.labels.items()):
            denominator = 2 * counts['tp'] + counts['fp'] + counts['fn']
            sources[source][key] = {**dict(counts),
                                   'f1': 2 * counts['tp'] / denominator if denominator else 0.0}
        return {source: {'labels': labels, 'macro_f1': sum(value['f1'] for value in labels.values()) / len(labels)}
                for source, labels in sources.items()}


def evaluate_multi_choice(rows, probabilities, n_bins=15):
    """Independent Bernoulli metrics; empty gold/predicted sets are valid."""
    import math
    from numbers import Integral
    from .metrics import expected_calibration_error

    if len(rows) != len(probabilities) or not rows:
        raise ValueError("Rows and probabilities must have equal nonzero length")
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    counts = Counter(rows=len(rows))
    observations = []
    for row, values in zip(rows, probabilities):
        target = row["target"]
        threshold = row.get("threshold", 0.5)
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("Multi-choice threshold must be in [0, 1]")
        if (not values or len(values) != len(target)
                or any(value not in (0, 1) for value in target)
                or any(not math.isfinite(value) or not 0 <= value <= 1 for value in values)):
            raise ValueError("Multi-choice requires aligned binary targets and finite probabilities")
        predicted = [value >= threshold for value in values]
        counts["exact_set_correct"] += predicted == [bool(value) for value in target]
        counts["predicted_positive"] += sum(predicted)
        counts["gold_positive"] += sum(target)
        for positive, probability, gold in zip(predicted, values, target):
            counts["true_positive"] += positive and gold == 1
            counts["false_positive"] += positive and gold == 0
            counts["false_negative"] += not positive and gold == 1
            counts["candidate_count"] += 1
            counts["brier_sum"] += (probability - gold) ** 2
            counts["cross_entropy_sum"] -= (
                gold * math.log(max(probability, 1e-15))
                + (1 - gold) * math.log(max(1 - probability, 1e-15)))
            observations.append((probability, gold))
    tp, fp, fn = (counts[key] for key in ("true_positive", "false_positive", "false_negative"))
    total = counts["candidate_count"]
    return {
        "rows": len(rows), "exact_set_correct": counts["exact_set_correct"],
        "exact_set_accuracy": counts["exact_set_correct"] / len(rows),
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "micro_precision": tp / (tp + fp) if tp + fp else None,
        "micro_recall": tp / (tp + fn) if tp + fn else None,
        "micro_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "candidate_count": total,
        "candidate_cross_entropy": counts["cross_entropy_sum"] / total,
        "candidate_brier": counts["brier_sum"] / total,
        "candidate_ece": expected_calibration_error(observations, n_bins),
        "calibration_bins": n_bins,
        "mean_predicted_cardinality": counts["predicted_positive"] / len(rows),
        "mean_gold_cardinality": counts["gold_positive"] / len(rows),
    }
