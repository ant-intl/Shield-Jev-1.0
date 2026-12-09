"""Read the normalized candidate benchmark JSON used by the category folders."""
from .base import BaseEvaluator
from .registry import normalize_name
from core.records import request_definition


class NormalizedBenchmarkEvaluator(BaseEvaluator):
    question_types = ("choice", "score", "noul")
    protocol = "normalized-candidate-json-v1"

    def __init__(self, benchmark):
        self.name = normalize_name(benchmark.group) + "__" + normalize_name(benchmark.source_name)
        self.group = benchmark.group
        self.source_name = benchmark.source_name

    def validate_record(self, record):
        super().validate_record(record)
        question = request_definition(record)[1]
        if question["type"] == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, dict) or not criteria:
                raise ValueError(f"{self.name}/{record['id']}: missing choice criteria")
            if any(label not in criteria for label in record["label"]):
                raise ValueError(f"{self.name}/{record['id']}: gold outside candidates")
        split = str(record.get("metadata", {}).get("split", "")).casefold()
        if split in ("train", "training", "calibration"):
            raise ValueError(f"{self.name}/{record['id']}: training/calibration row in evaluation input")
