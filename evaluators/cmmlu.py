"""Full CMMLU test CSVs, one header row; adapt to the shared choice contract."""
import csv
from pathlib import Path
from .base import BaseEvaluator


class CMMLUEvaluator(BaseEvaluator):
    name = "cmmlu"

    def load_records(self, path):
        files = sorted(Path(path).glob("*.csv"))
        if not files:
            raise ValueError("CMMLU directory contains no CSV files")
        for file in files:
            with file.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                if header[-1].strip().lower() != "answer":
                    raise ValueError(f"Unexpected CMMLU header: {file}")
                for number, row in enumerate(reader, start=2):
                    if not row or row[0] == "-":
                        continue
                    if len(row) != 7 or row[-1].strip() not in "ABCD" or len(row[-1].strip()) != 1:
                        raise ValueError(f"Invalid CMMLU record: {file}:{number}")
                    yield {"id": file.stem + ":" + row[0], "tag": file.stem, "state": row[1],
                           "question": {"type": "choice", "instructions": "选择唯一正确的答案。",
                                        "criteria": dict(zip("ABCD", row[2:6]))},
                           "label": [row[-1].strip()], "metadata": {"csv_line": number}}
