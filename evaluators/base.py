from abc import ABC
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
import json
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable
from clients.base import BaseClient, ModelResponse
from tqdm import tqdm
from metrics.calibration import benchmark_calibration
from core.records import canonical_record, request_definition

@dataclass(frozen=True)
class EvaluationTask:
    task_id: str; state: Any; question: dict[str, Any]; label: list[Any]
    metadata: dict[str, Any] = field(default_factory=dict)
@dataclass
class Prediction:
    task_id: str; label: list[Any]; choice: str | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    correct: bool = False; error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    tag: str | None = None
@dataclass
class EvaluationResult:
    benchmark: str; tag: str; model: str; total: int = 0; correct: int = 0; skipped: int = 0; errors: int = 0
    predictions: list[Prediction] = field(default_factory=list)
    @property
    def attempted(self): return self.total - self.errors
    @property
    def wrong(self): return self.total - self.correct - self.errors
    @property
    def accuracy(self): return self.correct / self.total if self.total else 0.0
    def as_dict(self):
        predictions = [asdict(x) for x in self.predictions]
        return {"benchmark":self.benchmark,"tag":self.tag,"model":self.model,"total":self.total,"attempted":self.attempted,"correct":self.correct,"wrong":self.wrong,"skipped":self.skipped,"errors":self.errors,"accuracy":self.accuracy,"predictions":predictions,
                **benchmark_calibration(predictions)}

class BaseEvaluator(ABC):
    name: str
    question_types = ("choice",)

    def summarize(self, datasets):
        total = sum(row["total"] for row in datasets)
        correct = sum(row["correct"] for row in datasets)
        return {"total": total, "correct": correct, "errors": sum(row["errors"] for row in datasets),
                "accuracy": correct / total if total else 0.0,
                "tag_macro_accuracy": sum(row["accuracy"] for row in datasets) / len(datasets),
                **benchmark_calibration(prediction for row in datasets for prediction in row["predictions"])}

    def load_records(self, path: Path) -> Iterable[dict[str, Any]]:
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{self.name}: dataset root must be a JSON array")
        yield from records

    def validate_record(self, record: dict[str, Any]) -> None:
        required = {"id", "tag", "state", "question", "label", "metadata"}
        missing = required - set(record)
        if missing:
            raise ValueError(f"{self.name}: record is missing {sorted(missing)}")
        if not isinstance(record["label"], list):
            raise ValueError(f"{self.name}/{record['id']}: label must be a list")
        question_type = canonical_record(record, source=self.name)['kind']
        if question_type not in self.question_types:
            raise ValueError(f"{self.name}/{record['id']}: unsupported question type {question_type!r}")

    def build_task(self, record: dict[str, Any]) -> EvaluationTask | None:
        self.validate_record(record)
        if not record["label"]:
            return None
        row = canonical_record(record, source=self.name)
        return EvaluationTask(str(row['id']), row['state'], request_definition(row)[1], list(row['label']),
                              {'tag': row['tag'], **row['metadata']})
    def is_correct(self, task: EvaluationTask, response: ModelResponse) -> bool:
        return response.choice in task.label
    def get_tag(self, path: Path) -> str:
        return "all"
    def prepare_tasks(self, records, limit=None):
        """Stable per-tag row identities shared by serial and multi-device runs."""
        tasks, skipped = [], 0
        for row_index, record in enumerate(records):
            task = self.build_task(record)
            if task is None:
                skipped += 1
                continue
            if limit is not None and len(tasks) >= limit:
                break
            tasks.append(replace(task, task_id=f"{task.task_id}#row{row_index}"))
        return tasks, skipped
    def _evaluate_task(self, task: EvaluationTask, client: BaseClient, retry: int) -> Prediction:
        for attempt in range(retry + 1):
            try:
                response = client.score(task.state, task.question)
                correct = self.is_correct(task, response)
                return Prediction(task.task_id, task.label, response.choice, response.probabilities, correct, raw=response.raw, tag=task.metadata.get("tag"))
            except Exception as exc:
                if attempt == retry:
                    return Prediction(task.task_id, task.label, error=f"{type(exc).__name__}: {exc}", tag=task.metadata.get("tag"))

    def _evaluate_batch(self, tasks, client, retry):
        if len(tasks) == 1:
            return [self._evaluate_task(tasks[0], client, retry)]
        try:
            responses = client.score_batch([(task.state, task.question) for task in tasks])
            if len(responses) != len(tasks):
                raise ValueError("Batch response count differs from task count")
        except Exception:
            # Release the failed batch's frames before retrying smaller groups;
            # a long record must not turn the other records into errors.
            pass
        else:
            predictions = []
            for task, response in zip(tasks, responses):
                try:
                    predictions.append(Prediction(task.task_id, task.label, response.choice,
                        response.probabilities, self.is_correct(task, response), raw=response.raw,
                        tag=task.metadata.get("tag")))
                except Exception as error:
                    predictions.append(Prediction(task.task_id, task.label,
                        error=f"{type(error).__name__}: {error}", tag=task.metadata.get("tag")))
            return predictions
        middle = len(tasks) // 2
        return self._evaluate_batch(tasks[:middle], client, retry) + self._evaluate_batch(tasks[middle:], client, retry)

    def evaluate(self, path: str | Path, client: BaseClient, limit: int | None = None, num_works: int = 1, tag: str | None = None, retry: int = 0, batch_size: int = 1) -> EvaluationResult:
        dataset_path = Path(path)
        result = EvaluationResult(self.name, tag or self.get_tag(dataset_path), client.model)
        tasks, result.skipped = self.prepare_tasks(self.load_records(dataset_path), limit)
        result.total = len(tasks)
        if num_works < 1 or batch_size < 1:
            raise ValueError("num_works and batch_size must be at least 1")
        if batch_size > 1 and num_works != 1:
            raise ValueError("Use one model worker for batched GPU inference")
        ordered = [None] * len(tasks)
        pending = []
        for index, task in enumerate(tasks):
            cached = getattr(self, "cached_predictions", {}).get((result.tag, task.task_id))
            if cached is None:
                pending.append((index, task))
            else:
                if cached.label != task.label or cached.tag != result.tag:
                    raise ValueError("Cached prediction label or tag differs from current task")
                ordered[index] = cached
                result.correct += int(cached.correct)
                result.errors += int(cached.error is not None)

        def outcomes():
            if num_works == 1:
                # Math-Verify's bounded parser requires the main thread.
                # Keep batch boundaries tied to original row positions, so A/B
                # resume prefixes cannot shift every subsequent batch.
                for _, members in groupby(pending, key=lambda item: item[0] // batch_size):
                    group = list(members)
                    predictions = self._evaluate_batch([task for _, task in group], client, retry)
                    yield from zip((index for index, _ in group), predictions)
            else:
                with ThreadPoolExecutor(max_workers=num_works) as executor:
                    futures = {executor.submit(self._evaluate_task, task, client, retry): index for index, task in pending}
                    for future in as_completed(futures):
                        yield futures[future], future.result()

        restored = result.total - len(pending)
        with tqdm(total=result.total, initial=restored, desc=f"{self.name}:{result.tag}", unit="item", dynamic_ncols=True) as progress:
            for completed, (index, prediction) in enumerate(outcomes(), start=restored + 1):
                if hasattr(self, "on_prediction"):
                    self.on_prediction(prediction)
                ordered[index] = prediction
                result.correct += int(prediction.correct)
                result.errors += int(prediction.error is not None)
                wrong = completed - result.correct - result.errors
                progress.set_postfix(C=result.correct, W=wrong, E=result.errors, P=result.total-completed)
                progress.update(1)
        result.predictions = ordered
        return result

    def evaluate_by_tag(self, path: str | Path, client: BaseClient, limit: int | None = None, num_works: int = 1, retry: int = 0, batch_size: int = 1) -> Iterable[EvaluationResult]:
        dataset_path = Path(path)
        records = list(self.load_records(dataset_path))
        tags = list(dict.fromkeys(str(record.get("tag", "all")) for record in records))
        for tag in tags:
            tagged_records = [record for record in records if str(record.get("tag", "all")) == tag]
            original_loader = self.load_records
            self.load_records = lambda _path, rows=tagged_records: iter(rows)
            try:
                result = self.evaluate(dataset_path, client, limit, num_works, tag, retry, batch_size)
                yield result
            finally:
                self.load_records = original_loader
