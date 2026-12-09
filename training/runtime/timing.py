from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks


class StepTimer:
    def __init__(self, device, directory=None, rank=0):
        self.device = torch.device(device)
        self.rank = rank
        self.handle = None
        if directory is not None:
            destination = Path(directory)
            destination.mkdir(parents=True, exist_ok=True)
            self.handle = (destination / f'timing-rank-{rank}.jsonl').open('a', buffering=1)
        self.lock = threading.Lock()
        self.active = False

    def begin(self, step):
        if not hasattr(self, 'first_step'):
            self.first_step = step
        self.step, self.phases, self.communication = step, {}, []
        self.wall_start = time.perf_counter()
        self.origin = self.event()
        self.active = True

    def detail_enabled(self):
        return self.active and (self.step <= self.first_step + 2 or self.step % 100 == 0)

    @staticmethod
    def union_duration(intervals):
        total, end = 0., float('-inf')
        for first, last in sorted(intervals):
            total += max(0., last - max(first, end))
            end = max(end, last)
        return total

    def event(self):
        if self.device.type == 'cpu':
            return None
        with torch.cuda.device(self.device):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
        return event

    @contextmanager
    def phase(self, name):
        started, first = time.perf_counter(), self.event()
        yield
        last = self.event()
        self.phases.setdefault(name, []).append((time.perf_counter() - started, first, last))

    def finish(self, **fields):
        if self.device.type != 'cpu':
            torch.cuda.synchronize(self.device)
        self.active = False
        phases = {name: {'host_seconds': sum(item[0] for item in values),
                         'device_interval_ms': sum(first.elapsed_time(last) for _, first, last in values)
                         if self.device.type != 'cpu' else None,
                         'calls': len(values)} for name, values in self.phases.items()}
        buckets = []
        intervals = []
        for bucket in self.communication:
            first, last = bucket.pop('events')
            bucket['device_interval_ms'] = first.elapsed_time(last) if first is not None else None
            if first is not None:
                bucket['start_device_ms'] = self.origin.elapsed_time(first)
                bucket['end_device_ms'] = self.origin.elapsed_time(last)
                intervals.append((bucket['start_device_ms'], bucket['end_device_ms']))
            buckets.append(bucket)
        record = {'step': self.step, 'rank': self.rank, 'device': str(self.device),
                  'host_step_seconds': time.perf_counter() - self.wall_start,
                  'phases': phases, 'gradient_buckets': buckets,
                  'communication_interval_ms': self.union_duration(intervals)
                  if self.device.type != 'cpu' else None,
                  'communication_bucket_interval_sum_ms': sum(item['device_interval_ms'] for item in buckets)
                  if self.device.type != 'cpu' else None,
                  'interval_semantics': 'GPU stream intervals; communication includes queueing and rank-arrival waits; backward includes overlapping communication',
                  **fields}
        if self.handle:
            self.handle.write(json.dumps(record) + '\n')
        return record

    def close(self):
        if self.handle:
            self.handle.close()


def timed_allreduce(timer: StepTimer, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    if not timer.active:
        raise RuntimeError('梯度通信发生在更新计时范围之外')
    started, first = time.perf_counter(), timer.event()
    size = bucket.buffer().numel() * bucket.buffer().element_size()
    future = default_hooks.allreduce_hook(None, bucket)

    def completed(result):
        last = timer.event()
        with timer.lock:
            timer.communication.append({'bucket': bucket.index(), 'bytes': size,
                'host_callback_seconds': time.perf_counter() - started, 'events': (first, last)})
        return result.value()

    return future.then(completed)
