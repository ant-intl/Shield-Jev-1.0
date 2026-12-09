"""Internal legal-control classification, using the observed source taxonomy."""
from .base import BaseEvaluator


class InternalLegalClassificationEvaluator(BaseEvaluator):
    name = "internal_legal_classification"

    def validate_record(self, record):
        super().validate_record(record)
        if record["tag"] != "legal_classification":
            raise ValueError("Internal legal classification requires its own tag")
        criteria = record["question"].get("criteria")
        if not isinstance(criteria, dict) or len(criteria) < 2:
            raise ValueError("Legal classification needs a fixed candidate taxonomy")
        if len(record["label"]) != 1 or record["label"][0] not in criteria:
            raise ValueError("Legal classification gold ID is absent from taxonomy")
