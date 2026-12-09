from .base import BaseEvaluator
class JevBenchEvaluator(BaseEvaluator):
    name = "jevbench"
    question_types = ("choice", "score", "noul")
    tags = {"easy", "original", "hard"}
    def validate_record(self, record):
        super().validate_record(record)
        if record["tag"] not in self.tags: raise ValueError(f"{self.name}/{record['id']}: unknown tag {record['tag']}")
