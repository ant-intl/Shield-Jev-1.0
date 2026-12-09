"""One catalog for benchmark names, paths, evaluators and inference modes."""
from dataclasses import dataclass
from pathlib import Path

# Physical folders can change independently of the agreed reporting groups.
DOMAIN_GROUP_SOURCES = {
    'ALL_FINANCE': {'cfbenchmark', 'cflue', 'fineval', 'financeiq', 'fineva'},
    'ALL_LAW': {'lexam', 'lawbench', 'legalbench', 'lexeval', 'lexglue'},
}

SOURCE_ALIASES = {"ML-ESG-3-Test": "ML-ESG-3"}


@dataclass(frozen=True)
class Benchmark:
    name: str
    path: str
    evaluator: str
    mode: str = "scalar"
    group: str | None = "GENERAL"
    source_name: str | None = None

    def data_path(self, root, general_root=None):
        relative = Path(self.path)
        if relative.is_absolute():
            return relative
        root = Path(root)
        public = root / "jev_bench" if (root / "jev_bench").is_dir() else root
        if self.path.startswith("benchmark/general/"):
            tail = self.path.removeprefix("benchmark/general/")
            candidates = [public / "GENERAL" / tail]
            if general_root is not None:
                candidates.append(Path(general_root) / tail)
            candidates += [public.parent / "llm_bench" / tail, root / self.path]
        else:
            tail = self.path.removeprefix("benchmarks/")
            candidates = [public / (self.group or "GENERAL") / tail,
                          root / self.path, public / tail]
        for candidate in candidates:
            found = existing_case_path(candidate)
            if found is not None:
                return found
        return candidates[0]


def existing_case_path(path):
    """Resolve only the requested components, including FinRIskAtlas's casing."""
    path = Path(path)
    if path.exists():
        return path
    missing = []
    parent = path
    while not parent.exists() and parent != parent.parent:
        missing.append(parent.name)
        parent = parent.parent
    for component in reversed(missing):
        if not parent.is_dir():
            return None
        matches = [child for child in parent.iterdir() if child.name.casefold() == component.casefold()]
        if len(matches) > 1:
            raise ValueError("Ambiguous case variants: " + str(path))
        if not matches:
            return None
        parent = matches[0]
    return parent if parent.exists() else None


BENCHMARKS = (
    Benchmark("CodeJudgeBench", "benchmarks/CodeJudgeBench/codejudgebench.json", "CodeJudgeBenchEvaluator"),
    Benchmark("CriticBench", "benchmarks/CriticBench/criticbench.json", "CriticBenchEvaluator"),
    Benchmark("FinRiskAtlas", "benchmarks/FinRiskAtlas/finriskatlas.json", "FinRiskAtlasEvaluator",
              group="ALL_ANTGROUP"),
    Benchmark("JudgeBench", "benchmarks/JudgeBench/judgebench.json", "JudgeBenchEvaluator"),
    Benchmark("JudgeLM", "benchmarks/JudgeLM/judgelm.json", "JudgeLMEvaluator"),
    Benchmark("JudgerBench-Chatbot-Arena", "benchmarks/JudgerBench-Chatbot-Arena/judgerbench_chatbot_arena.json", "JudgerBenchChatbotArenaEvaluator"),
    Benchmark("PRMBench", "benchmarks/PRMBench/prmbench.json", "PRMBenchEvaluator"),
    Benchmark("ProcessBench", "benchmarks/ProcessBench/processbench.json", "ProcessBenchEvaluator"),
    Benchmark("RAGTruth", "benchmarks/RAGTruth/ragtruth.json", "RAGTruthEvaluator"),
    Benchmark("RM-Bench", "benchmarks/RM-Bench/rmbench.json", "RMBenchEvaluator"),
    Benchmark("JevBench", "benchmarks/jevbench/jevbench.json", "JevBenchEvaluator"),
    Benchmark("RewardBench", "benchmarks/reward-bench/rewardbench.json", "RewardBenchEvaluator"),
    Benchmark("CMMLU", "benchmark/general/cmmlu", "CMMLUEvaluator"),
)

# Math500 is excluded from routine runs per the 2026-10-24 project decision.
# Keep its reader registered for historical results and an explicit future request.
OPTIONAL_BENCHMARKS = (
    Benchmark("Math500", "benchmark/general/math500.json", "Math500Evaluator", "generation", group=None),
    Benchmark("InternalLegalClassification", "legal_classification/legal_classification.json",
              "InternalLegalClassificationEvaluator", group="ALL_ANTGROUP"),
)
REGISTERED_BENCHMARKS = BENCHMARKS + OPTIONAL_BENCHMARKS


def normalize_name(name):
    return "".join(character for character in name.casefold() if character.isalnum())


def select_benchmarks(names):
    lookup = {normalize_name(bench.name): bench for bench in REGISTERED_BENCHMARKS}
    selected = []
    for name in names:
        try:
            bench = lookup[normalize_name(name)]
        except KeyError:
            raise ValueError(f"Unknown benchmark {name!r}; use --list") from None
        if bench not in selected:
            selected.append(bench)
    return selected


def benchmark_for_path(path):
    normalized = str(path).replace("\\", "/").rstrip("/")
    parts = Path(normalized).parts
    # Namespaces keep GRC/CMMLU distinct from the independent GENERAL CMMLU.
    for group in ("ALL_GRC", "ALL_FINANCE", "ALL_LAW", "ALL_ANTGROUP"):
        positions = [index for index, part in enumerate(parts) if part.casefold() == group.casefold()]
        if not positions:
            continue
        index = positions[-1]
        tail = parts[index + 1:]
        if len(tail) < 2 or not normalized.casefold().endswith(".json"):
            break
        source = tail[-2]
        if group in DOMAIN_GROUP_SOURCES:
            group = 'ALL_GRC'
        if group == "ALL_ANTGROUP" and normalize_name(source) in ("finriskatlas", "legalclassification"):
            break
        return Benchmark(group + "::" + source, normalized, "NormalizedBenchmarkEvaluator",
                         group=group, source_name=source)
    for bench in REGISTERED_BENCHMARKS:
        suffix = bench.path if bench.path.startswith("benchmarks/") else bench.path.split("/")[-1]
        suffixes = {suffix, suffix.removeprefix("benchmarks/")}
        if bench.name == "FinRiskAtlas":
            suffixes.add("FinRiskAtlas/iid-holdout-209.json")
        if any(normalized.casefold() == item.casefold()
               or normalized.casefold().endswith("/" + item.casefold()) for item in suffixes):
            return bench
    raise ValueError(f"No evaluator found for {path}")
