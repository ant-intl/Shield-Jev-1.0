from .base import BaseEvaluator
class JudgeBenchEvaluator(BaseEvaluator):
    name = "judgebench"
    def validate_record(self, record):
        super().validate_record(record)
        if set(record["question"]["criteria"]) != {"A", "B", "tie"}: raise ValueError(f"{self.name}/{record['id']}: expected A/B/tie")
