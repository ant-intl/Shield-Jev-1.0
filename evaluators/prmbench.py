from .base import BaseEvaluator
class PRMBenchEvaluator(BaseEvaluator):
    name = "prmbench"
    def validate_record(self, record):
        super().validate_record(record)
        if len(record["question"].get("criteria", {})) != 2: raise ValueError(f"{self.name}/{record['id']}: expected an original/modified pair")
