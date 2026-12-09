from .base import BaseEvaluator
class CriticBenchEvaluator(BaseEvaluator):
    name = "criticbench"
    def validate_record(self, record):
        super().validate_record(record)
        if set(record["question"]["criteria"]) != {"correct", "incorrect"}: raise ValueError(f"{self.name}/{record['id']}: invalid correctness labels")
