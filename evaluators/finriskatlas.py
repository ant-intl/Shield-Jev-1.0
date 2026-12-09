from .base import BaseEvaluator
class FinRiskAtlasEvaluator(BaseEvaluator):
    name = "finriskatlas"
    tags = {"case_topic_classification", "qa_company_compare", "qa_person_compare", "law_win_decision"}
    def validate_record(self, record):
        super().validate_record(record)
        if record["tag"] not in self.tags: raise ValueError(f"{self.name}/{record['id']}: unknown tag {record['tag']}")
