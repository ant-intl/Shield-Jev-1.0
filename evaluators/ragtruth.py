from .base import BaseEvaluator
class RAGTruthEvaluator(BaseEvaluator):
    name = "ragtruth"
    def validate_record(self, record):
        super().validate_record(record)
        if set(record["question"]["criteria"]) != {"faithful", "hallucinated"}: raise ValueError(f"{self.name}/{record['id']}: invalid hallucination labels")
