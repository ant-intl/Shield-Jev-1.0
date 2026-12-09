"""Shard inference across DDP ranks and preserve original output order."""
import hashlib
import json
from pathlib import Path
import torch.distributed as dist


def evaluate_distributed(model, rows, path, batch_size=1):
    from training.runtime.evaluation import evaluate
    rank, world = dist.get_rank(), dist.get_world_size()
    path = Path(path)
    shard_path = path.with_name(path.stem + f'.rank-{rank}.jsonl')
    local = evaluate(model, rows[rank::world], shard_path,
                     description=f'valid:rank-{rank}:{path.stem}', batch_size=batch_size)
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(local, gathered, dst=0)
    if rank != 0:
        return None
    indexed = [(rank_index + offset * world, value)
               for rank_index, shard in enumerate(gathered)
               for offset, value in enumerate(shard)]
    indexed.sort(key=lambda item: item[0])
    if [index for index, _ in indexed] != list(range(len(rows))):
        raise RuntimeError('Distributed evaluation coverage mismatch')
    values = [value for _, value in indexed]
    with path.open('w') as handle:
        for value in values:
            handle.write(json.dumps(value) + '\n')
    return values


def validation_metrics_distributed(model, datasets, destination, selected_metrics, batch_size, method=None):
    from metrics.calibration import evaluate_decisions
    from metrics.metrics import softmax
    metrics = {}
    for name, rows in datasets.items():
        path = Path(destination) / (hashlib.sha256(name.encode()).hexdigest() + '.jsonl')
        values = evaluate_distributed(model, rows, path, batch_size)
        if dist.get_rank() == 0:
            if method is None:
                metrics[name] = evaluate_decisions(rows, [row['probabilities'] for row in values], selected_metrics)
            else:
                import torch
                metrics[name] = method.metrics([torch.tensor(row['logits']) for row in values],rows,selected_metrics)
            metrics[name]['mean_latency_seconds'] = sum(row['latency_seconds'] for row in values) / len(values)
    return metrics
