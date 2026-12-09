"""DDP decision batching, full-answer loss, and auditable frozen JSONL input."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

from core.records import canonical_record, validate_record
from training.data.storage import DATA_ROOT, MERGED_ROOT, data_path


def batch_indices(step, micro, rank, world_size, microbatch, accumulation):
    """One contiguous global update; no padding, cycling, or repeated rank shards."""
    if min(world_size, microbatch, accumulation) < 1 or not 0 <= rank < world_size:
        raise ValueError("invalid distributed batch geometry")
    if step < 0 or not 0 <= micro < accumulation:
        raise ValueError("invalid update/micro cursor")
    start = ((step * accumulation + micro) * world_size + rank) * microbatch
    return list(range(start, start + microbatch))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class FrozenRows:
    """Offsets, not millions of Python records, are replicated on each rank."""
    def __init__(self, manifest_path, split='train'):
        self.manifest_path = Path(manifest_path).resolve()
        root = MERGED_ROOT if self.manifest_path.is_relative_to(MERGED_ROOT) else DATA_ROOT
        data_path(self.manifest_path, root)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.split = split
        self.entries = []
        self.files = []
        seen = set()
        for item in self.manifest[split]:
            path = Path(item['path'])
            if not path.is_absolute():
                path = self.manifest_path.parent / path
            root = MERGED_ROOT if path.is_relative_to(MERGED_ROOT) else DATA_ROOT
            path = data_path(path, root)
            if 'bytes' in item and path.stat().st_size != item['bytes']:
                raise ValueError('数据文件大小不同：' + str(path))
            count = 0
            with path.open('rb') as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    role = 'train' if split in ('train', 'training') else 'calibration' if split == 'calibration' else 'evaluation'
                    validate_record(row, role=role, location=str(path))
                    if row['split'] not in item.get('splits', [item.get('split', split)]) or row['id'] in seen:
                        raise ValueError('wrong split or duplicate decision id: ' + row['id'])
                    seen.add(row['id'])
                    self.entries.append((len(self.files), offset))
                    count += 1
            if count != item['rows']:
                raise ValueError('row count mismatch: ' + str(path))
            self.files.append(path)
        order_spec = self.manifest.get(split + '_order')
        if order_spec is not None:
            order_path = Path(order_spec['path'])
            if not order_path.is_absolute():
                order_path = self.manifest_path.parent / order_path
            order_path = data_path(order_path, MERGED_ROOT)
            order = json.loads(order_path.read_text())
            if (len(order) != order_spec['rows'] or any(type(i) is not int or not 0 <= i < len(self.entries) for i in order)):
                raise ValueError('冻结抽样顺序的数量或索引无效')
            self.entries = [self.entries[i] for i in order]
        self.handles = [path.open('rb') for path in self.files]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        file_index, offset = self.entries[index]
        handle = self.handles[file_index]
        handle.seek(offset)
        role = 'train' if self.split in ('train', 'training') else 'calibration' if self.split == 'calibration' else 'evaluation'
        return canonical_record(json.loads(handle.readline()), source=str(self.files[file_index]), role=role)

    def close(self):
        for handle in self.handles:
            handle.close()


def decision_loss_module(model, brier_weight=0.1, method=None):
    if method is None:
        raise ValueError("decision_loss_module requires an explicit ShieldJevMethod instance")
    return method.loss_module(model)


def accumulated_backward(ddp_model, batches):
    """One all-reduce per update; DDP averages rank means, micros are equal size."""
    import torch
    loss_sum, tokens = 0., 0
    for micro, rows in enumerate(batches):
        context = ddp_model.no_sync() if micro < len(batches) - 1 else nullcontext()
        # no_sync must enclose both forward and backward.
        with context:
            loss = ddp_model(rows)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            (loss / len(batches)).backward()
        loss_sum += loss.detach().item() / len(batches)
        tokens += ddp_model.module.input_tokens
    return loss_sum, tokens
