from .base import BaseEvaluator
class JudgeLMEvaluator(BaseEvaluator):
    name = "judgelm"
    def validate_record(self, record):
        super().validate_record(record)
        if record["tag"] != "all": raise ValueError(f"{self.name}/{record['id']}: tag must be all")
