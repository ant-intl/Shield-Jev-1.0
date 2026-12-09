"""Shared evaluation and metrics; method-neutral."""
import hashlib,json,time
from pathlib import Path

def evaluate(model, rows, path, description=None, batch_size=1):
    import torch
    from training.runtime.model_parallel import configure_inference_chunking
    configure_inference_chunking(model.backbone.config)
    model.eval()
    rows = list(rows)
    results = []
    progress = None
    if description:
        from tqdm import tqdm
        progress = tqdm(total=len(rows), desc=description, unit="row",
                        dynamic_ncols=True, leave=True)
    with torch.inference_mode(), open(path, "w") as handle:
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            torch.cuda.synchronize()
            start = time.perf_counter()
            batch_logits = [value.float() for value in model(batch)]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            for row, logits in zip(batch, batch_logits):
                result = {"id": row["id"], "kind": row["kind"], "source": row["source"],
                          "group_id": row["group_id"],
                          "question_id": row["metadata"].get("question_id", row["kind"]),
                          "target_basis": row["metadata"].get("target_basis", "hard_label"),
                          "target": row["target"], "logits": logits.cpu().tolist(),
                          "probabilities": (logits.sigmoid() if row["kind"]=="multi-choice" else logits.softmax(-1)).cpu().tolist(),
                          "latency_seconds": elapsed / len(batch)}
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                results.append(result)
            if progress:
                progress.update(len(batch))
    if progress:
        progress.close()
    return results

def validation_dataset_name(path):
    """Return a stable dataset name relative to the repository data directory."""
    path = Path(path).resolve().parent
    try:
        return path.relative_to(Path(__file__).resolve().parent.parent / "data").as_posix()
    except ValueError:
        return path.as_posix()


def validation_metrics(model, datasets, temporary_directory, selected_metrics, softmax, phase, batch_size):
    """Evaluate validation datasets independently so their metrics never merge."""
    metrics = {}
    from metrics.calibration import evaluate_decisions
    for name, rows in datasets.items():
        values = evaluate(model, rows, Path(temporary_directory) / (hashlib.sha256(name.encode()).hexdigest() + ".jsonl"),
                          description=f"{phase}:{name}", batch_size=batch_size)
        probabilities = [row["probabilities"] for row in values]
        metrics[name] = evaluate_decisions(rows, probabilities, selected_metrics)
        metrics[name]["mean_latency_seconds"] = sum(row["latency_seconds"] for row in values) / len(values)
    return metrics


def validate_frozen(model, manifest_path, limit, rank, world, dist, torch, objective=None):
    from metrics.calibration import evaluate_selected, decision_probabilities
    from training.runtime.distributed import FrozenRows
    from training.runtime.model_parallel import configure_inference_chunking
    configure_inference_chunking(model.backbone.config)
    rows = FrozenRows(manifest_path, 'validation')
    results = []
    model.eval()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for index in range(rank, min(len(rows), limit or len(rows)), world):
            row = rows[index]
            logits = model([row])[0].float()
            results.append({'id': row['id'], 'kind': row['kind'], 'target': row['target'],
                            'p': decision_probabilities(logits.cpu().tolist(), row['kind']),
                            'answer_keys': row.get('answer_keys', [str(i) for i in range(len(row['target']))]),
                            'dataset': row['metadata'].get('performance_bucket', row.get('source_id', row['source']))})
    all_results = [None] * world if rank == 0 else None
    dist.gather_object(results, all_results, dst=0)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metric = None
    if rank == 0:
        values = [row for part in all_results for row in part]
        if objective == 'openjev':
            from evaluators.unified_metrics import Metrics
            grouped = {}
            for row in values:
                group = grouped.setdefault(row['dataset'], Metrics())
                group.add({**row, 'probabilities': row['p'], 'source_id': row['dataset'],
                           'threshold': .5, 'audit': {'truncation': False}})
            metric = {name: group.result() for name, group in grouped.items()}
        else:
            metric = {name: evaluate_selected([row['target'] for row in values if row['dataset'] == name],
                                              [row['p'] for row in values if row['dataset'] == name],
                                              ['accuracy', 'nll', 'brier', 'ece'])
                      for name in sorted({row['dataset'] for row in values})}
    rows.close()
    model.train()
    return {'seconds': elapsed, 'datasets': metric, 'temperature': 1.}
