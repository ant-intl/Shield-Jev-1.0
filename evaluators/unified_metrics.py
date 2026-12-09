from collections import Counter, defaultdict
import math
from metrics.multilabel import MultilabelCounts
from .groups import source_domain


def is_valid_prediction(row):
    values, keys = row.get('probabilities') or [], row.get('answer_keys') or []
    audit = row.get('audit') or {}
    if (row.get('kind') not in ('choice', 'score', 'noul', 'multi-choice') or len(values) != len(keys)
            or not values or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in values)):
        return False
    if row["kind"] != "multi-choice" and not math.isclose(sum(values), 1, abs_tol=1e-6):
        return False
    if audit.get("truncation") is not False:
        return False
    if row['kind'] == 'multi-choice':
        if (len(row['target']) != len(values) or any(type(value) not in (int, float) or value not in (0, 1) for value in row['target']) or
                type(row['threshold']) not in (int, float) or not 0 <= row['threshold'] <= 1):
            return False
    if 'inference_seconds' in audit:
        seconds = audit['inference_seconds']
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            return False
    return not row.get('error')


def validate_prediction(row):
    if not is_valid_prediction(row):
        raise ValueError('预测缺少有效的完整候选概率或完整输入记录')


class Metrics:
    def __init__(self):
        self.sums = Counter()
        self.hard_bins = defaultdict(Counter)
        self.binary_bins = defaultdict(Counter)
        self.process = defaultdict(Counter)
        self.multi_labels = MultilabelCounts()
        self.noul = NoulMetrics()

    def add(self, row):
        validate_prediction(row)
        values, target = row["probabilities"], row["target"]
        supervision = row.get('supervision')
        supervision_type = supervision.get('type') if isinstance(supervision, dict) else supervision
        s = self.sums
        s["rows"] += 1
        if 'inference_seconds' in row['audit']:
            s['timed_rows'] += 1
            s['inference_seconds'] += row['audit']['inference_seconds']
            s['native_calls'] += row['audit']['native_calls']
        if row["kind"] == "multi-choice":
            self.multi_labels.add(row)
            selected = [p >= row["threshold"] for p in values]
            s["multi_rows"] += 1
            s["multi_exact_correct"] += selected == [bool(v) for v in target]
            for index, (probability, gold) in enumerate(zip(values, target)):
                positive = probability >= row["threshold"]
                s["tp"] += positive and gold == 1
                s["fp"] += positive and gold == 0
                s["fn"] += not positive and gold == 1
                s["binary_candidates"] += 1
                s["binary_brier"] += (probability - gold) ** 2
                s["binary_ce"] -= gold * math.log(max(probability, 1e-15)) + (1 - gold) * math.log(max(1 - probability, 1e-15))
                label = 'positive' if gold == 1 else 'negative'
                s[label + '_candidates'] += 1
                s[label + '_probability'] += probability
                logits = row['audit'].get('logits')
                if logits is not None:
                    if len(logits) != len(values) or any(not math.isfinite(value) for value in logits):
                        raise ValueError('Invalid native logits')
                    s[label + '_logit_count'] += 1
                    s[label + '_logit_sum'] += logits[index]
                bucket = self.binary_bins[min(14, int(probability * 15))]
                bucket["rows"] += 1
                bucket["probability_sum"] += probability
                bucket["positive_sum"] += gold
            return
        chosen = max(range(len(values)), key=values.__getitem__)
        if row['kind'] == 'noul':
            self.noul.add(values, target, row['answer_keys'])
        labels = row.get("labels")
        if labels is not None or max(target) == 1:
            use_labels = labels is not None and bool(labels) and set(labels).issubset(row["answer_keys"])
            correct = row["answer_keys"][chosen] in labels if use_labels else target[chosen] == 1
            s["accuracy_rows"] += 1
            s["correct"] += correct
            if labels is None or len(labels) == 1:
                s["hard_rows"] += 1
                s["hard_correct"] += correct
                bucket = self.hard_bins[min(14, int(values[chosen] * 15))]
                bucket["rows"] += 1
                bucket["correct"] += correct
                bucket["confidence_sum"] += values[chosen]
            if row["source_id"] == "processbench" and labels is not None:
                group = self.process[row["task_id"]]
                category = "clean" if labels == ["all_correct"] else "error"
                group[category + "_rows"] += 1
                group[category + "_correct"] += correct
        else:
            s["soft_rows"] += 1
            s["soft_selected_vote_mass"] += target[chosen]
            s["soft_probability_vote_agreement"] += sum(p * t for p, t in zip(values, target))
        if target is not None and supervision_type != 'acceptable_label_set':
            kind = "hard" if max(target) == 1 else "soft"
            s[kind + "_ce"] -= sum(t * math.log(max(p, 1e-15)) for p, t in zip(values, target))
            s[kind + "_brier"] += sum((p - t) ** 2 for p, t in zip(values, target))
            if row["kind"] == "score" and "score_values" in row:
                scale = row["score_values"]
                if len(scale) != len(values) or any(type(value) not in (int, float) or not math.isfinite(value) for value in scale):
                    raise ValueError("Invalid original score scale")
                s["score_rows"] += 1
                s["ordinal_vote_mae"] += sum(t * abs(scale[chosen] - scale[index]) for index, t in enumerate(target))

    def result(self):
        s = self.sums
        def average(name, count):
            return s[name] / s[count] if s[count] else None
        denominator = 2 * s["tp"] + s["fp"] + s["fn"]
        result = {"rows": s["rows"], "accuracy_rows": s["accuracy_rows"], "correct": s["correct"],
                  'timing': {'rows': s['timed_rows'], 'total_inference_seconds': s['inference_seconds'],
                             'mean_inference_seconds': average('inference_seconds', 'timed_rows'), 'native_calls': s['native_calls']},
                  "accuracy": average("correct", "accuracy_rows"),
                  "score": {"rows": s["score_rows"], "ordinal_vote_mae": average("ordinal_vote_mae", "score_rows")},
                  "hard_categorical": {"rows": s["hard_rows"], "correct": s["hard_correct"],
                      "accuracy": average("hard_correct", "hard_rows"),
                      "ece_15": sum(abs(b["correct"] - b["confidence_sum"]) for b in self.hard_bins.values()) / s["hard_rows"] if s["hard_rows"] else None,
                      "cross_entropy": average("hard_ce", "hard_rows"), "brier": average("hard_brier", "hard_rows"),
                      "bins": [{"bin_index": i, **dict(self.hard_bins[i])} for i in range(15)]},
                  "soft_categorical": {"rows": s["soft_rows"], "cross_entropy": average("soft_ce", "soft_rows"),
                      "brier": average("soft_brier", "soft_rows"),
                      "selected_label_vote_mass": average("soft_selected_vote_mass", "soft_rows"),
                      "probability_vote_agreement": average("soft_probability_vote_agreement", "soft_rows")},
                  "multi_choice": {"rows": s["multi_rows"], "exact_set_correct": s["multi_exact_correct"],
                      "exact_set_accuracy": average("multi_exact_correct", "multi_rows"),
                      "true_positive": s["tp"], "false_positive": s["fp"], "false_negative": s["fn"],
                      "micro_f1": 2 * s["tp"] / denominator if denominator else None,
                      "candidate_count": s["binary_candidates"],
                      "candidate_cross_entropy": average("binary_ce", "binary_candidates"),
                      "candidate_brier": average("binary_brier", "binary_candidates"),
                      "candidate_ece_15": sum(abs(b["positive_sum"] - b["probability_sum"]) for b in self.binary_bins.values()) / s["binary_candidates"] if s["binary_candidates"] else None,
                      'positive_mean_probability': average('positive_probability', 'positive_candidates'),
                      'negative_mean_probability': average('negative_probability', 'negative_candidates'),
                      'positive_mean_logit': average('positive_logit_sum', 'positive_logit_count'),
                      'negative_mean_logit': average('negative_logit_sum', 'negative_logit_count'),
                      "bins": [{"bin_index": i, **dict(self.binary_bins[i])} for i in range(15)]}}
        if self.process:
            groups = {}
            for name, counts in self.process.items():
                error_acc = counts["error_correct"] / counts["error_rows"] if counts["error_rows"] else 0
                clean_acc = counts["clean_correct"] / counts["clean_rows"] if counts["clean_rows"] else 0
                groups[name] = {**dict(counts), "error_accuracy": error_acc, "correct_accuracy": clean_acc,
                                "f1": 2 * error_acc * clean_acc / (error_acc + clean_acc) if error_acc + clean_acc else 0}
            result["processbench"] = {"protocol": "processbench-full-solution-v2", "by_tag": groups,
                                      "macro_f1": sum(g["f1"] for g in groups.values()) / len(groups)}
        result['noul'] = self.noul.result()
        result['multi_choice']['by_source'] = self.multi_labels.result()
        return result


class NoulMetrics:
    def __init__(self):
        self.sums = Counter()

    def add(self, values, target, keys):
        if keys != ['false', 'true'] or len(values) != 2 or len(target) != 2:
            raise ValueError('Noul 候选必须保持 false、true 顺序')
        if (any(not math.isfinite(p) or not 0 <= p <= 1 for p in values)
                or not math.isclose(sum(values), 1, abs_tol=1e-6)
                or any(not math.isfinite(t) or not 0 <= t <= 1 for t in target)
                or not math.isclose(sum(target), 1, abs_tol=1e-6)):
            raise ValueError('Noul 概率或目标无效')
        s = self.sums
        if max(target) != 1:
            s['noul_soft_rows'] += 1
            return
        gold = target.index(1)
        chosen = int(values[1] > values[0])
        key = ('tn', 'fp', 'fn', 'tp')[2 * gold + chosen]
        s['noul_' + key] += 1
        s['noul_yes_probability_sum'] += values[1]
        s['noul_gold_yes_probability_sum' if gold else 'noul_gold_no_probability_sum'] += values[1]
        s['noul_ties'] += values[0] == values[1]

    def result(self):
        s = self.sums
        tp, fp, fn, tn = (s['noul_' + key] for key in ('tp', 'fp', 'fn', 'tn'))
        rows, yes, no = tp + fp + fn + tn, tp + fn, tn + fp
        return {
            'rows': rows, 'soft_rows': s['noul_soft_rows'], 'correct': tp + tn,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'gold_yes': yes, 'gold_no': no, 'predicted_yes': tp + fp,
            'accuracy': (tp + tn) / rows if rows else None,
            'yes_recall': tp / yes if yes else None,
            'no_recall': tn / no if no else None,
            'yes_precision': tp / (tp + fp) if tp + fp else None,
            'gold_yes_rate': yes / rows if rows else None,
            'predicted_yes_rate': (tp + fp) / rows if rows else None,
            'mean_yes_probability': s['noul_yes_probability_sum'] / rows if rows else None,
            'gold_yes_mean_probability': s['noul_gold_yes_probability_sum'] / yes if yes else None,
            'gold_no_mean_probability': s['noul_gold_no_probability_sum'] / no if no else None,
            'ties': s['noul_ties'],
        }


class GroupedMetrics:
    def __init__(self):
        self.groups = defaultdict(Metrics, {"all": Metrics()})

    def add(self, row):
        keys = ["all", "group/" + row["group"], "dataset/" + row["dataset"],
                "source/" + row["source_id"], "task/" + row["source_id"] + "/" + row["task_id"], "kind/" + row["kind"]]
        domain = source_domain(row['source_id'])
        if row['group'] == 'ALL_GRC' and domain:
            keys.append('group/' + domain)
        for key in keys:
            self.groups[key].add(row)

    def result(self):
        return {name: metric.result() for name, metric in self.groups.items()}
