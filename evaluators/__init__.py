"""Shared benchmark API; listing/planning does not import inference dependencies."""
from importlib import import_module
from pathlib import Path
from .registry import BENCHMARKS, REGISTERED_BENCHMARKS, benchmark_for_path


def _evaluator_class(bench):
    if bench.evaluator == "NormalizedBenchmarkEvaluator":
        return getattr(import_module(".normalized", __name__), bench.evaluator)
    module = import_module("." + Path(bench.path).stem, __name__)
    return getattr(module, bench.evaluator)


def get_evaluator(data_path, model_type=None, custom_template_config=None,
                  num_few_shot=0, few_shot_examples=None, few_shot_seed=42):
    bench = benchmark_for_path(data_path)
    evaluator = _evaluator_class(bench)
    return evaluator(bench) if bench.evaluator == "NormalizedBenchmarkEvaluator" else evaluator()


def __getattr__(name):
    # Preserve the benchmark branch's class exports and evaluator mapping.
    if name == "EVALUATOR_MAP":
        return {bench.path: _evaluator_class(bench) for bench in REGISTERED_BENCHMARKS}
    if name in {"BaseEvaluator", "EvaluationResult", "EvaluationTask", "Prediction"}:
        return getattr(import_module(".base", __name__), name)
    for bench in REGISTERED_BENCHMARKS:
        if name == bench.evaluator:
            return _evaluator_class(bench)
    raise AttributeError(name)
