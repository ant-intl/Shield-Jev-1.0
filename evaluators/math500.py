"""Math500 free-answer evaluation; generation is separate from scalar scoring."""
import json
from .base import BaseEvaluator


class Math500Evaluator(BaseEvaluator):
    name = "math500"

    def load_records(self, path):
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle):
                if not line.strip():
                    continue
                item = json.loads(line)
                yield {"id": str(item.get("unique_id", number)), "tag": item["subject"],
                       "state": item["problem"],
                       "question": {"type": "choice", "instructions":
                           "Solve this mathematics problem. Return only the final answer inside \\boxed{}."},
                       "label": [item["answer"]], "metadata": {"level": item["level"]}}

    def is_correct(self, task, response):
        from math_verify import parse, verify
        # Gold and full response are parsed independently; gold is never a model input.
        gold = parse("\\boxed{" + task.label[0] + "}")
        prediction = parse(response.choice or "")
        return bool(gold and prediction and verify(gold, prediction))
