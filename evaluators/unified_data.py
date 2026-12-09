from collections import Counter
import json
from pathlib import Path

from core.records import canonical_record, iter_records, model_record, request_definition

from .easy_benchmarks import is_easy_benchmark
from .unified_config import EXCLUDED_OVERLENGTH_INPUTS, digest, file_sha


def normalize(row, dataset, index, compiled=None):
    bound = any(name in row.get('metadata', {}) for name in ('original_request', 'inference_request'))
    if dataset['format'] != 'jsonl' or not bound:
        row = canonical_record(row, source=dataset['id'], compiled=compiled)
    if not any(name in row['metadata'] for name in ('original_request', 'inference_request')):
        key, definition = request_definition(row)
        row['metadata']['inference_request'] = {'key': key, 'definition': definition}
    compiled = model_record(row)
    keys = compiled["answer_keys"]
    target = row["target"]
    supervision = row.get('supervision')
    supervision_type = supervision.get('type') if isinstance(supervision, dict) else supervision
    acceptable = supervision_type == 'acceptable_label_set'
    kind = compiled["kind"]
    if acceptable:
        supervision = "acceptable_label_set"
    elif kind == "multi-choice":
        supervision = "independent_binary"
    else:
        supervision = "hard_categorical" if max(target) == 1 else "soft_categorical"
    result = {**row, "id": str(row["id"]), "dataset": dataset["id"], "index": index,
              "source_id": str(row.get("source_id", dataset["id"])), "task_id": str(row.get("task_id", "all")),
              "group": dataset["group"], "kind": kind,
              "compiled": compiled, "answer_keys": keys, "target": target,
              "supervision": {"type": supervision}}
    if "labels" in row:
        result["labels"] = row["labels"]
    for field in ("source_protocol", "score_values"):
        if field in row:
            result[field] = row[field]
    result['input_key'] = digest([compiled, target, supervision])
    return result


def inputs_identity(dataset):
    path = Path(dataset["path"])
    if dataset["format"] == "grc_directory":
        from .grc_sources import input_files
        return {str(item): file_sha(item) for item in input_files(path, dataset["group"], dataset["selection"].get("source_ids"))}
    if dataset["format"] == "benchmark":
        from .registry import benchmark_for_path
        if benchmark_for_path(path).evaluator == "NormalizedBenchmarkEvaluator":
            from .grc_sources import input_files
            return {str(item): file_sha(item) for item in input_files(path, dataset["group"], dataset["selection"].get("source_ids"))}
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if dataset["format"] == "multi_choice_manifest":
        from .multichoice import load_manifest
        manifest = load_manifest(path)
        files = [path] + [Path(item["path"]) for item in manifest["files"]]
    if dataset["format"] == "grc_manifest":
        manifest = json.loads(path.read_text())
        if manifest["protocol"] not in ('grc-typed-benchmark-v1', 'decision-record-v1'):
            raise ValueError("Expected a frozen GRC decision manifest")
        if manifest["records"] != sum(item["rows"] for item in manifest["files"] if item["role"] == "main"):
            raise ValueError("Manifest main row count differs")
        files = [path]
        for item in manifest["files"] + manifest["canonical_files"] + manifest.get("distribution_dependencies", []) + manifest.get("external_development_references", []):
            actual = file_sha(item["path"])
            if actual != item["sha256"]:
                raise ValueError("Bound GRC input changed: " + item["path"])
            files.append(Path(item["path"]))
    if not files:
        raise ValueError("Dataset contains no input files")
    return {str(item): file_sha(item) for item in dict.fromkeys(files)}


def original_rows(dataset):
    path = Path(dataset["path"])
    if dataset["format"] == "grc_directory":
        from .grc_sources import original_rows as category_rows
        yield from category_rows(path, dataset["group"], dataset["selection"].get("source_ids"))
        return
    if dataset["format"] == "multi_choice_manifest":
        from .multichoice import original_rows as multi_choice_rows
        yield from multi_choice_rows(path)
        return
    if dataset["format"] == "benchmark":
        from evaluators import get_evaluator
        from evaluators.registry import benchmark_for_path, normalize_name
        specification = benchmark_for_path(path)
        configured = dataset['benchmark']
        if '::' in configured:
            from .groups import evaluation_group
            group, source = configured.split('::', 1)
            configured = evaluation_group(group) + '::' + source
        if normalize_name(specification.name) != normalize_name(configured):
            raise ValueError("Configured benchmark name differs from its registered data path")
        if specification.evaluator == "NormalizedBenchmarkEvaluator":
            from .grc_sources import original_rows as category_rows
            yield from category_rows(path, dataset["group"], dataset["selection"].get("source_ids"))
            return
        evaluator = get_evaluator(path)
        if evaluator.name == "math500":
            raise ValueError("This entry evaluates typed decisions")
        for index, original in enumerate(evaluator.load_records(path)):
            task = evaluator.build_task(original)
            if task is None:
                continue
            from core.api import compile_request
            compiled = compile_request(task.state, {"decision": task.question})[0]
            labels = [str(value) for value in task.label]
            if compiled["kind"] == "noul":
                labels = [{"no": "false", "yes": "true"}.get(value, value) for value in labels]
            if not set(labels) <= set(compiled["answer_keys"]):
                raise ValueError("Original benchmark label is outside its answer space")
            target = [float(key in labels) for key in compiled["answer_keys"]] if len(labels) == 1 or compiled["kind"] == "multi-choice" else None
            yield {"id": str(task.task_id) + "#row" + str(index), "state": task.state,
                   "question": task.question, "target": target, "labels": labels,
                   "source_id": evaluator.name, "task_id": str(task.metadata.get("tag", "all"))}, compiled
        return
    if dataset["format"] == "grc_manifest":
        manifest = json.loads(path.read_text())
        files = [item for item in manifest["files"] if item["role"] == "main"]
    else:
        files = [{"path": str(path)}]
    for item in files:
        count = 0
        for row in iter_records(item['path'], source=dataset['id'], prepared=dataset['format'] == 'jsonl'):
            count += 1
            yield row, None
        if "rows" in item and count != item["rows"]:
            raise ValueError("Frozen data row count differs: " + item["path"])


def iter_dataset(dataset, *, exclude_easy_benchmarks=False, excluded_overlength=None, uid_filter=None):
    selected = dataset["selection"]
    selected_ids = set(selected['ids']) if 'ids' in selected else None
    excluded_ids = set(selected.get('exclude_ids', []))
    seen = set()
    found = set()
    found_sources = set()
    tag_counts = Counter()
    yielded = 0
    excluded = 0
    for original, compiled in original_rows(dataset):
        identifier = str(original["id"])
        if identifier in seen:
            raise ValueError("Duplicate original decision ID: " + identifier)
        seen.add(identifier)
        if identifier in excluded_ids and identifier not in EXCLUDED_OVERLENGTH_INPUTS:
            continue
        if selected_ids is not None and identifier not in selected_ids:
            continue
        if "source_ids" in selected and original.get("source_id", dataset["id"]) not in selected["source_ids"]:
            continue
        found_sources.add(original.get('source_id', dataset['id']))
        kind = original['question']['type'] if isinstance(original['question'], dict) else original['kind']
        if "kinds" in selected and kind not in selected["kinds"]:
            continue
        if identifier in excluded_ids:
            excluded += 1
            found.add(identifier)
            if excluded_overlength is not None:
                excluded_overlength.append({
                    "id": identifier, "dataset": dataset["id"],
                    "source_id": original.get("source_id", dataset["id"]),
                    "reason": "known_overlength_input",
                    "reference_model": "elephant-1",
                    "reference_request_tokens": EXCLUDED_OVERLENGTH_INPUTS[identifier],
                    "reference_context_limit_tokens": 262144,
                })
            continue
        if exclude_easy_benchmarks and is_easy_benchmark(original.get("source_id", dataset["id"]), original):
            excluded += 1
            if selected_ids is not None:
                found.add(identifier)
            continue
        if "limit" in selected and yielded >= selected["limit"]:
            continue
        tag = (original.get("source_id", dataset["id"]), original.get("tag", original.get("task_id", "all")))
        if "limit_per_tag" in selected and tag_counts[tag] >= selected["limit_per_tag"]:
            continue
        tag_counts[tag] += 1
        found.add(identifier)
        row_uid = digest([dataset["id"], identifier])
        if uid_filter is not None and row_uid not in uid_filter:
            yielded += 1
            yield None
            continue
        row = normalize(original, dataset, yielded, compiled)
        row["uid"] = row_uid
        yielded += 1
        yield row
    if "ids" in selected and found != set(selected["ids"]):
        raise ValueError("Selected original IDs are missing or excluded: " + str(set(selected["ids"]) - found))
    if 'source_ids' in selected and set(selected['source_ids']) != found_sources:
        raise ValueError('所选来源缺失：' + str(sorted(set(selected['source_ids']) - found_sources)))
    if not yielded and not excluded:
        raise ValueError("Dataset selection is empty: " + dataset["id"])


def iter_inputs(config, *, excluded_overlength=None, uid_filter=None):
    offset = 0
    for dataset in config["datasets"]:
        exclude = config.get("exclude_easy_benchmarks", True) and dataset["group"] == "ALL_GRC"
        for row in iter_dataset(dataset, exclude_easy_benchmarks=exclude,
                                excluded_overlength=excluded_overlength, uid_filter=uid_filter):
            if row is not None:
                row["index"] = offset
                if "uid" not in row:
                    row["uid"] = digest([row["dataset"], row["id"]])
                yield row
            offset += 1
    if not offset:
        raise ValueError("No evaluation decisions remain after dataset selection")


def scope(config):
    counts = Counter()
    sources = Counter()
    candidates = positives = 0
    ordered = []
    excluded_overlength = []
    for row in iter_inputs(config, excluded_overlength=excluded_overlength):
        ordered.append([row['uid'], row['input_key']])
        counts[row["dataset"]] += 1
        sources[row["source_id"]] += 1
        candidates += len(row['answer_keys'])
        if row['kind'] == 'multi-choice':
            positives += sum(row['target'])
    return {"rows": len(ordered), "datasets": dict(counts), "sources": dict(sources),
            "excluded_overlength_rows": len(excluded_overlength),
            "excluded_overlength": excluded_overlength,
            'candidate_decisions': candidates, 'multi_choice_positive_candidates': positives,
            'ordered_inputs_key': digest(ordered)}
