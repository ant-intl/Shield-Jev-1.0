from .base import BaseEvaluator
class RMBenchEvaluator(BaseEvaluator):
    name = "rmbench"
    def validate_record(self, record):
        super().validate_record(record)
        if len(record["question"].get("criteria", {})) != 2: raise ValueError(f"{self.name}/{record['id']}: expected a preference pair")
