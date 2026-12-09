from dataclasses import replace
import re

from .base import BaseEvaluator


class ProcessBenchEvaluator(BaseEvaluator):
    name = "processbench"
    protocol = "processbench-full-solution-v2"

    def validate_record(self, record):
        super().validate_record(record)
        criteria = record["question"].get("criteria", {})
        steps = [key for key in criteria if key != "all_correct"]
        if "all_correct" not in criteria or not steps:
            raise ValueError(f"{self.name}/{record['id']}: steps and all_correct are required")
        if any(not re.fullmatch(r"step_[1-9]\d*", key) for key in steps):
            raise ValueError(f"{self.name}/{record['id']}: invalid step key")
        if sorted(int(key[5:]) for key in steps) != list(range(1, len(steps) + 1)):
            raise ValueError(f"{self.name}/{record['id']}: steps must be contiguous and one-based")
        if not isinstance(record["state"], str) or any(not isinstance(criteria[key], str) or not criteria[key].strip() for key in steps):
            raise ValueError(f"{self.name}/{record['id']}: problem and steps must be text")
        if len(record["label"]) != 1 or record["label"][0] not in criteria:
            raise ValueError(f"{self.name}/{record['id']}: one declared answer is required")

    def build_task(self, record):
        task = super().build_task(record)
        criteria = record["question"]["criteria"]
        keys = sorted((key for key in criteria if key != "all_correct"), key=lambda key: int(key[5:]))
        solution = "\n\n".join(f"<{key}>\n{criteria[key]}\n</{key}>" for key in keys)
        state = f"[Math Problem]\n{task.state}\n\n[Complete Solution]\n{solution}"
        question = {"type": "choice", "instructions":
            "Review the complete solution step by step. Identify the earliest incorrect step, "
            "not a correct step or an error after an earlier error. Steps are indexed from 1. "
            "Select all_correct only if every step is correct.",
            "criteria": {key: f"The first incorrect step is {key}; every preceding step is correct." for key in keys}}
        question["criteria"]["all_correct"] = "Every step in the complete solution is correct."
        return replace(task, state=state, question=question)

    def summarize(self, datasets):
        metrics = super().summarize(datasets)
        by_tag = {}
        for result in datasets:
            predictions = result["predictions"]
            erroneous = [row for row in predictions if row["label"] != ["all_correct"]]
            clean = [row for row in predictions if row["label"] == ["all_correct"]]
            error_acc = sum(row["correct"] for row in erroneous) / len(erroneous) if erroneous else 0.0
            correct_acc = sum(row["correct"] for row in clean) / len(clean) if clean else 0.0
            by_tag[result["tag"]] = {"error_total": len(erroneous), "correct_total": len(clean),
                "error_acc": error_acc, "correct_acc": correct_acc,
                "f1": 2 * error_acc * correct_acc / (error_acc + correct_acc) if error_acc + correct_acc else 0.0}
        metrics.update(primary_metric="macro_f1", macro_f1=sum(row["f1"] for row in by_tag.values()) / len(by_tag),
                       by_tag=by_tag, protocol=self.protocol)
        return metrics
