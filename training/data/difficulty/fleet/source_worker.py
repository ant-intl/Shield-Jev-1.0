import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import threading
import time

from training.data.difficulty.fleet.source_claims import acquire_claim
from training.data.difficulty.fleet.source_ranges import DEFAULT_WORK_BYTES, work_units
from training.data.difficulty.fleet.worker import telemetry
from training.data.storage import read_json, write_json
from training.runtime.environment import stage_local_model


def records(chunk, source, root):
    path = Path(source['path'])
    stat = path.stat()
    if stat.st_size != source['bytes'] or stat.st_mtime_ns != source['mtime_ns']:
        raise ValueError(f'运行期间源文件发生变化：{path}')
    with path.open('rb') as stream:
        stream.seek(chunk['offset'])
        if chunk['parts'] > 1:
            index = root / 'offsets' / f"{chunk['idx'] - chunk['skip']}.json"
            if not index.exists():
                starts = {chunk['parent_rows'] * i // chunk['parts'] for i in range(chunk['parts'])}
                positions = []
                for i in range(chunk['parent_rows']):
                    if i in starts:
                        positions.append(stream.tell())
                    stream.readline()
                temporary = index.with_suffix(f'.{os.getpid()}.{os.uname().nodename}.pending')
                temporary.write_text(json.dumps(positions))
                temporary.replace(index)
            stream.seek(read_json(index)[chunk['part']])
        for n in range(chunk['rows']):
            offset = stream.tell()
            raw = stream.readline()
            row = json.loads(raw)
            if row['source_id'] != chunk['source'] or row['domain'] != source['domain'] or row['split'] != 'train':
                raise ValueError(f'原题来源、领域或划分不同：{path} {offset}')
            meta = row.get('metadata', {})
            task = meta.get('question_id', meta.get('native_task', row.get('task_id', 'all')))
            entry = dict(idx=chunk['idx'] + n, uid=[row['source_id'], str(row['id'])], id=str(row['id']),
                         source=row['source_id'], domain=row['domain'], task=str(task), kind=row['kind'],
                         k=len(row['options']), offset=offset, size=len(raw), group_id=row.get('group_id', row['id']))
            yield entry, row


def score_chunk(model, config, chunk, source, output, prefix_sources, *, prefix_recheck=True, group_prefix=False):
    from training.data.difficulty import batched
    pending = output.with_suffix('.pending')
    windows = iter(batched.raw_windows(records(chunk, source, output.parent.parent)))

    def prepare_next():
        window = next(windows, None)
        if window is not None:
            return batched.encode_window(model.tokenizer, window, config['max_input_tokens'])

    total_tokens = 0
    count = 0
    with pending.open('w') as stream, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare_next)
        while (encoded := future.result()) is not None:
            future = pool.submit(prepare_next)
            for record in batched.score_window(model, encoded, None, prefix_sources=prefix_sources,
                                               prefix_recheck=prefix_recheck, group_prefix=group_prefix):
                stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
                total_tokens += record['total_input_tokens']
                count += 1
    if count != chunk['rows']:
        raise ValueError(f'批次题数不同：{output}')
    pending.replace(output)
    return total_tokens


def verify_prefix(model, config, units, spec, root, sources, rank, *, prefix_recheck=True, group_prefix=False):
    import torch
    from training.data.difficulty import batched
    # 各卡从不同的真实任务块选题，比较相同输入的两条评分路径。
    eligible = [unit for unit in units if unit['source'] in sources]
    by_offset = sorted(eligible, key=lambda unit: unit['idx'])
    strata = by_offset[(2 * rank + 1) * len(by_offset) // (2 * config['shards'])]
    diagnostics = []
    for unit in (eligible[rank % len(eligible)], strata):
        sample = list(islice(records(unit, spec['files'][unit['source']], root), 2))
        encoded = batched.encode_window(model.tokenizer, sample, config['max_input_tokens'])
        batched.score_window(model, encoded, None, prefix_sources=sources, prefix_recheck=prefix_recheck,
                             group_prefix=group_prefix)
        torch.cuda.reset_peak_memory_stats()
        reference = batched.score_window(model, encoded, None, prefix_sources=sources if group_prefix else (),
                                         prefix_recheck=prefix_recheck)
        reference_peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        actual = batched.score_window(model, encoded, None, prefix_sources=sources, prefix_recheck=prefix_recheck,
                                      group_prefix=group_prefix)
        cached_peak = torch.cuda.max_memory_allocated()
        for old, new in zip(reference, actual, strict=True):
            a, b = old['logits'], new['logits']
            predicted = (lambda z: [x >= 0 for x in z]) if old['kind'] == 'multi-choice' else (
                lambda z: max(range(len(z)), key=z.__getitem__))
            delta = max(abs(x - y) for x, y in zip(a, b, strict=True))
            diagnostics.append(dict(id=old['id'], prefix=new['shared_prefix_tokens'],
                reused_group_prefix_tokens=new.get('reused_group_prefix_tokens', 0),
                candidates=len(b), input_tokens=old['input_tokens'], total_input_tokens=old['total_input_tokens'],
                max_logit_difference=delta, nll_difference=abs(old['nll'] - new['nll']),
                same_prediction=predicted(a) == predicted(b), independent_seconds=old['inference_seconds'],
                reference_mode='question_prefix' if group_prefix else 'independent_candidates',
                cached_seconds=new['inference_seconds'], rechecked_tokens=new['rechecked_input_tokens'],
                independent_peak_memory_bytes=reference_peak, cached_peak_memory_bytes=cached_peak,
                prefix_recheck=prefix_recheck))
    run_id = os.environ.get('TORCHELASTIC_RUN_ID', 'local')
    write_json(root / 'verification' / run_id / f'{rank:03d}.json', diagnostics)
    verified_key = 'reused_group_prefix_tokens' if group_prefix else 'prefix'
    if not any(item[verified_key] for item in diagnostics) or any(
            ((group_prefix or prefix_recheck) and not item['same_prediction']) or item['max_logit_difference'] > 0.08
            or item['nll_difference'] > 0.02 for item in diagnostics):
        raise ValueError('同题前缀复用校验未通过')


def run(config, rank, prefix_sources, *, prefix_recheck=True, group_prefix=False, verify_prefix_only=False,
        verify_all_ranks=False):
    import torch
    from training.data.difficulty import batched
    root = Path(config['output_dir'])
    spec = read_json(root / 'ranges.json')
    if spec['config'] != config or not 0 <= rank < config['shards']:
        raise ValueError('运行配置或分片编号不同')
    chunks = root / 'chunks'
    chunks.mkdir(exist_ok=True)
    claims = root / 'claims'
    claims.mkdir(exist_ok=True)
    (root / 'offsets').mkdir(exist_ok=True)
    model_path = Path(os.environ['SHIELD_JEV_CACHE_ROOT']) / 'models' / Path(config['baseline']['base']).name
    stage_local_model(config['baseline']['base'], model_path)
    batched.PROFILE.update(padded_tokens=config['padded_tokens'], max_sequences=config['max_sequences'])
    if group_prefix:
        batched.PROFILE['window_bytes'] = config.get('work_bytes', DEFAULT_WORK_BYTES)
    model = batched.scoring_model(config, 'cuda:0', local_model=model_path)
    status = root / f'worker-{rank:03d}.json'
    units = sorted(work_units(spec), key=lambda item: -item['cost'])
    if prefix_sources:
        ranks = range(config['shards']) if verify_all_ranks else (rank,)
        for verification_rank in ranks:
            verify_prefix(model, config, units, spec, root, prefix_sources, verification_rank,
                          prefix_recheck=prefix_recheck, group_prefix=group_prefix)
        if verify_prefix_only:
            return
        if int(os.environ.get('WORLD_SIZE', '1')) > 1:
            torch.distributed.init_process_group(backend='gloo')
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
    rows = tokens = 0
    for output in chunks.glob('*.jsonl'):
        if int((claims / output.stem).read_text()) == rank:
            with output.open() as stream:
                for line in stream:
                    rows += 1
                    tokens += json.loads(line)['total_input_tokens']
    restored_rows, restored_tokens = rows, tokens
    began = time.monotonic()
    for chunk in units:
        output = chunks / f"{chunk['idx']}.jsonl"
        if output.exists():
            continue
        if not acquire_claim(claims / str(chunk['idx']), rank):
            continue
        tokens += score_chunk(model, config, chunk, spec['files'][chunk['source']], output, prefix_sources,
                              prefix_recheck=prefix_recheck, group_prefix=group_prefix)
        rows += chunk['rows']
        seconds = time.monotonic() - began
        write_json(status, dict(state='running', rows=rows, tokens=tokens, source=chunk['source'],
                                restored_rows=restored_rows, restored_tokens=restored_tokens,
                                prefix_sources=prefix_sources, prefix_recheck=prefix_recheck, seconds=seconds,
                                tokens_per_second=(tokens - restored_tokens) / seconds,
                                peak_memory_bytes=torch.cuda.max_memory_reserved(),
                                total_memory_bytes=torch.cuda.get_device_properties(0).total_memory))
    write_json(status, {**(read_json(status) if status.exists() else {'rows': 0}), 'state': 'complete'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--job-gpus', type=int)
    parser.add_argument('--prefix-source', action='append', default=[])
    parser.add_argument('--prefix-recheck', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--group-prefix', action='store_true')
    parser.add_argument('--verify-prefix-only', action='store_true')
    parser.add_argument('--verify-all-ranks', action='store_true')
    args = parser.parse_args()
    if (args.verify_prefix_only or args.group_prefix) and not args.prefix_source:
        parser.error('共享前缀校验和分组复用需要指定 --prefix-source')
    if args.verify_all_ranks and (not args.verify_prefix_only or 'LOCAL_RANK' in os.environ):
        parser.error('--verify-all-ranks 仅支持单进程 --verify-prefix-only')
    world_size = 1
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        gpu = visible.split(',')[local_rank] if visible else str(local_rank)
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu, JEV_PHYSICAL_GPU=gpu)
        args.rank += int(os.environ['RANK'])
    if args.job_gpus is not None and args.job_gpus != world_size:
        raise ValueError(f'评分作业需要 {args.job_gpus} 个进程，实际启动 {world_size} 个')
    config = read_json(args.config)
    from training.data.difficulty.storage import scoring_outputs
    config = scoring_outputs(config)
    with (Path(config['output_dir']) / f'worker-{args.rank:03d}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        location = Path(config['output_dir']) / 'telemetry' / f'{args.rank:03d}'
        location.mkdir(parents=True, exist_ok=True)
        stopped = threading.Event()
        monitor = threading.Thread(target=telemetry, args=(location, stopped), daemon=True)
        monitor.start()
        try:
            run(config, args.rank, args.prefix_source, prefix_recheck=args.prefix_recheck,
                group_prefix=args.group_prefix, verify_prefix_only=args.verify_prefix_only,
                verify_all_ranks=args.verify_all_ranks)
        finally:
            stopped.set()
            monitor.join()
