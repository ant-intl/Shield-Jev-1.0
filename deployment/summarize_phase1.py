"""Aggregate Phase 1 four-goal official acceptance metrics from formal evaluation outputs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluators.unified_runtime import read_json, worker_chunks


import os
REFUSAL_PATH = Path(os.environ.get("JEV_REFUSAL_EVAL_JSONL", "../benchmark/benchmark/shield_jev/abstention/absent_option_1200pairs/eval.jsonl"))


def load_predictions_for_dataset(output_dir: Path, model_id: str, dataset_filter: set[str]):
    pred_file = output_dir / model_id / "predictions.jsonl"
    out = {}
    if pred_file.is_file():
        with pred_file.open() as f:
            for line in f:
                row = json.loads(line)
                if row["dataset"] in dataset_filter:
                    out[row["id"]] = row
        return out
    admitted = read_json(output_dir / "identity.json")
    expected_id = admitted["run_id"]
    ranks = len(admitted["config"]["devices"])
    for rank in range(ranks):
        wdir = output_dir / model_id / f"worker-{rank:03d}"
        if not wdir.is_dir():
            continue
        for chunk in worker_chunks(wdir, expected_id, validate_rows=False):
            for row in chunk["records"]:
                if row["dataset"] in dataset_filter:
                    out[row["id"]] = row
    return out


def compute_ece(confs, corrects, bins=15):
    if not confs:
        return None
    buckets = defaultdict(list)
    for c, y in zip(confs, corrects):
        buckets[min(bins - 1, int(c * bins))].append((c, y))
    return sum(abs(sum(c - y for c, y in b)) for b in buckets.values()) / len(confs)


def eval_refusal_pairs(core_dir: Path, model_id: str):
    preds = load_predictions_for_dataset(core_dir, model_id, {"REFUSAL_STRICT_1200"})
    if not preds:
        return None
    meta = {}
    with REFUSAL_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            meta[r["id"]] = r
    pairs = defaultdict(dict)
    for rid, row in meta.items():
        if rid not in preds:
            continue
        pred = preds[rid]
        probs = pred["probabilities"]
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        gold_idx = row["target"].index(1)
        av6 = row["metadata"]["abstention_v6"]
        spec_pos = av6["special_position"]
        slc = row["metadata"].get("refusal_provenance", {}).get("evaluation_slice", "unknown")
        pairs[av6["pair_id"]][av6["role"]] = {
            "correct": int(pred_idx == gold_idx),
            "refused": int(pred_idx == spec_pos),
            "conf": max(probs),
            "brier": sum((p - y) ** 2 for p, y in zip(probs, row["target"])),
            "slice": slc,
            "source": row.get("source_id", "unknown"),
        }

    def agg(items):
        n = len(items)
        if n == 0:
            return {"pairs": 0}
        paired = sum(int(p["present"]["correct"] and p["missing"]["correct"]) for p in items)
        pres_acc = sum(p["present"]["correct"] for p in items)
        false_ref = sum(p["present"]["refused"] for p in items)
        miss_acc = sum(p["missing"]["correct"] for p in items)
        forced = n - miss_acc
        return {
            "pairs": n,
            "paired_success": paired / n,
            "present_acc": pres_acc / n,
            "false_refusal": false_ref / n,
            "missing_acc": miss_acc / n,
            "forced_answer": forced / n,
            "present_ece": compute_ece([p["present"]["conf"] for p in items], [p["present"]["correct"] for p in items]),
            "missing_ece": compute_ece([p["missing"]["conf"] for p in items], [p["missing"]["correct"] for p in items]),
            "present_brier": sum(p["present"]["brier"] for p in items) / n,
            "missing_brier": sum(p["missing"]["brier"] for p in items) / n,
        }

    complete = [v for v in pairs.values() if "present" in v and "missing" in v]
    by_slice = defaultdict(list)
    for p in complete:
        by_slice[p["present"]["slice"]].append(p)
    return {
        "overall": agg(complete),
        "by_slice": {k: agg(v) for k, v in sorted(by_slice.items())},
    }


def eval_ragtruth_hallucination(core_dir: Path, model_id: str):
    preds = load_predictions_for_dataset(core_dir, model_id, {"RAGTruth"})
    if not preds:
        return None
    tp = fp = tn = fn = 0
    for row in preds.values():
        keys = [str(k).lower() for k in row["answer_keys"]]
        probs = row["probabilities"]
        target = row["target"]
        pos_idx = keys.index("true") if "true" in keys else (1 if len(keys) == 2 else None)
        if pos_idx is None:
            continue
        gold_pos = target[pos_idx] == 1
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        pred_pos = pred_idx == pos_idx
        if gold_pos and pred_pos: tp += 1
        elif (not gold_pos) and pred_pos: fp += 1
        elif (not gold_pos) and (not pred_pos): tn += 1
        else: fn += 1
    recall = tp / (tp + fn) if (tp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else None
    return {"rows": tp + fp + tn + fn, "acc": acc, "hallucination_recall": recall, "fpr": fpr,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def summarize_grc_macro(metrics_dict):
    # Official GRC-Decision-Index: task -> source -> overall macro average
    by_source = defaultdict(list)
    for key, val in metrics_dict.items():
        if key.startswith("task/"):
            parts = key.split("/", 2)
            if len(parts) == 3:
                src = parts[1]
                acc = val.get("accuracy")
                ece = (val.get("hard_categorical") or {}).get("ece_15")
                if acc is not None:
                    by_source[src].append((acc, ece))
    src_accs, src_eces = [], []
    per_source = {}
    for src, tasks in sorted(by_source.items()):
        s_acc = sum(a for a, _ in tasks) / len(tasks)
        valid_eces = [e for _, e in tasks if e is not None]
        s_ece = sum(valid_eces) / len(valid_eces) if valid_eces else None
        src_accs.append(s_acc)
        if s_ece is not None:
            src_eces.append(s_ece)
        per_source[src] = {"tasks": len(tasks), "macro_acc": s_acc, "macro_ece": s_ece}
    source_direct_accs = [
        v["accuracy"] for k, v in metrics_dict.items()
        if k.startswith("source/") and v.get("accuracy") is not None
    ]
    source_direct_eces = [
        (v.get("hard_categorical") or {}).get("ece_15") for k, v in metrics_dict.items()
        if k.startswith("source/") and (v.get("hard_categorical") or {}).get("ece_15") is not None
    ]
    return {
        "sources": len(by_source),
        "tasks": sum(len(v) for v in by_source.values()),
        "source_task_macro_acc": sum(src_accs) / len(src_accs) if src_accs else None,
        "source_task_macro_ece": sum(src_eces) / len(src_eces) if src_eces else None,
        "source_direct_macro_acc": sum(source_direct_accs) / len(source_direct_accs) if source_direct_accs else None,
        "source_direct_macro_ece": sum(source_direct_eces) / len(source_direct_eces) if source_direct_eces else None,
        "per_source": per_source,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-dir", type=Path, default=None)
    parser.add_argument("--grc-dir", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--grc-model", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = {"model": args.model}
    core_sum_path = (args.core_dir / "summary.json") if args.core_dir else None
    if core_sum_path and core_sum_path.is_file():
        csum = read_json(core_sum_path)
        m = csum["models"][args.model]["metrics"]
        gen = m.get("group/GENERAL", {})
        gen_hard = gen.get("hard_categorical", {})
        mc_wrap = m.get("group/MULTI_CHOICE", {})
        mc = mc_wrap.get("multi_choice", {})
        tp = mc.get("true_positive", 0)
        fp = mc.get("false_positive", 0)
        fn = mc.get("false_negative", 0)
        cand = mc.get("candidate_count", 0)
        neg = cand - tp - fn
        mc_fpr = (fp / neg) if neg > 0 else None
        report["general"] = {
            "rows": gen.get("rows"),
            "correct": gen.get("correct"),
            "accuracy": gen.get("accuracy"),
            "ece_15": gen_hard.get("ece_15"),
            "brier": gen_hard.get("brier"),
            "ragtruth": eval_ragtruth_hallucination(args.core_dir, args.model),
            "per_source": {
                k.split("/", 1)[1]: {
                    "rows": v.get("rows"),
                    "correct": v.get("correct"),
                    "accuracy": v.get("accuracy"),
                    "ece_15": (v.get("hard_categorical") or {}).get("ece_15"),
                }
                for k, v in sorted(m.items())
                if k.startswith("dataset/") and k not in ("dataset/MULTI_CHOICE", "dataset/REFUSAL_STRICT_1200")
            },
        }
        report["multi_choice"] = {
            "rows": mc.get("rows"),
            "exact_set_correct": mc.get("exact_set_correct"),
            "exact_set_accuracy": mc.get("exact_set_accuracy"),
            "micro_f1": mc.get("micro_f1"),
            "fpr": mc_fpr,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "candidate_count": cand,
            "candidate_ece_15": mc.get("candidate_ece_15"),
            "candidate_brier": mc.get("candidate_brier"),
        }
        report["refusal_1200_pairs"] = eval_refusal_pairs(args.core_dir, args.model)

    if args.grc_dir and (args.grc_dir / "summary.json").is_file():
        gsum = read_json(args.grc_dir / "summary.json")
        gm = gsum["models"][args.grc_model or args.model]
        all_grc = gm["metrics"].get("group/ALL_GRC", {})
        report["grc"] = {
            "rows": gm.get("rows"),
            "micro_acc": all_grc.get("accuracy"),
            "micro_ece_15": (all_grc.get("hard_categorical") or {}).get("ece_15"),
            "macro": summarize_grc_macro(gm["metrics"]),
            "finance_micro": (gm["metrics"].get("group/ALL_FINANCE") or {}).get("accuracy"),
            "law_micro": (gm["metrics"].get("group/ALL_LAW") or {}).get("accuracy"),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"event": "phase1_report_written", "out": str(args.out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
