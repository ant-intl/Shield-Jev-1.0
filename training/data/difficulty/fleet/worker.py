import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import threading
import time

import torch

from ..batched import PROFILE, encode_window, execution, raw_windows, score_window, scoring_model, select_real_cases
from ..inputs import normalize
from ..nll import measure
from ..runner import commits
from ..storage import digest, file_sha, read_json, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def runtime(value):
    if list(sys.version_info[:2]) != value['python_major_minor']:
        raise ValueError('作业Python主次版本与原环境不同')
    if {name: version(name) for name in value['packages']} != value['packages']:
        raise ValueError('作业依赖版本与冻结运行包不同')
    if value['version'] == 1:
        gpu_name = 'NVIDIA L20'
    elif value['version'] == 2:
        gpu_name = value['gpu_name']
    else:
        raise ValueError('未知的分片运行配置版本')
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != gpu_name:
        raise ValueError('分片设备与冻结配置不同')
    if execution(value['model_config']) != value['execution'] or PROFILE != value['profile']:
        raise ValueError('作业评分代码与冻结2B执行版本不同')
    return {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'packages': value['packages'], 'device': torch.cuda.get_device_name(0), 'hostname': os.uname().nodename}


def telemetry(location, stopped):
    command = ['nvidia-smi', '--query-gpu=uuid,name,utilization.gpu,memory.used,power.draw',
        '--format=csv,noheader,nounits']
    if os.environ.get('JEV_PHYSICAL_GPU') is not None:
        command += ['-i', os.environ['JEV_PHYSICAL_GPU']]
    with (location / 'gpu.jsonl').open('a', buffering=1) as stream:
        while not stopped.is_set():
            rows = list(csv.reader(subprocess.check_output(command, text=True).splitlines()))
            if len(rows) != 1:
                raise ValueError('分片GPU采样设备数量不同')
            gpu = rows[0]
            sample = {'time_utc': now(), 'uuid': gpu[0].strip(), 'name': gpu[1].strip(),
                'utilization': float(gpu[2]), 'memory_mib': float(gpu[3]), 'power_w': float(gpu[4])}
            stream.write(json.dumps(sample) + '\n')
            write_json(location / 'gpu-latest.json', sample)
            stopped.wait(10)


def admission(value):
    location = Path(value['output_dir']) / 'admission'
    location.mkdir(parents=True, exist_ok=True)
    actual_runtime = runtime(value)
    model = scoring_model(value['model_config'], 'cuda:0')
    short, cases = select_real_cases(value['model_config'])
    actual = score_window(model, encode_window(model.tokenizer, short + cases,
        value['model_config']['max_input_tokens']), digest(value['execution']))
    fixture = read_json(value['fixture'])
    if file_sha(value['fixture']) != value['fixture_sha256'] or len(fixture) != len(actual):
        raise ValueError('远程验收参考预测身份不同')
    maximum = 0.0
    for reference, row in zip(fixture, actual, strict=True):
        if reference['id'] != row['id'] or reference['new_correct'] != row['correct']:
            raise ValueError('远程GPU与已验收的真实题预测不同')
        if not torch.allclose(torch.tensor(row['logits']), torch.tensor(reference['new_logits']), atol=0.08, rtol=0.01):
            raise ValueError('远程 GPU 与冻结参照的 logits 不同')
        maximum = max(maximum, max(abs(a - b) for a, b in zip(row['logits'], reference['new_logits'], strict=True)))
    result = {'status': 'passed', 'rows': len(actual), 'max_logit_difference': maximum,
        'runtime': actual_runtime, 'execution_sha256': digest(value['execution']), 'time_utc': now()}
    write_json(location / 'result.json', result)
    print(json.dumps(result), flush=True)


def input_rows(connection, shard):
    current_path, stream = None, None
    try:
        for entry in connection.execute('SELECT * FROM records WHERE shard=? ORDER BY idx', (shard,)):
            entry = dict(entry)
            if entry['path'] != current_path:
                if stream is not None:
                    stream.close()
                current_path = entry['path']
                stream = Path(current_path).open('rb', buffering=4194304)
            stream.seek(entry['offset'])
            raw = stream.read(entry['size'])
            if hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('分片原题字节发生变化')
            original = json.loads(raw)
            normalized = normalize(original)
            if (str(original['id']) != entry['id'] or
                    digest({key: normalized[key] for key in ('kind', 'target', 'labels', 'answer_keys')}) != entry['label_sha256']):
                raise ValueError('分片原题身份或标签不同')
            yield entry, original
    finally:
        if stream is not None:
            stream.close()


def worker(value, manifest, shard):
    campaign_sha = file_sha(manifest)
    definition = next(row for row in value['shards'] if row['id'] == shard)
    location = Path(value['output_dir']) / 'shards' / f'{shard:03d}'
    location.mkdir(parents=True, exist_ok=True)
    with (location / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if file_sha(value['index']) != value['index_sha256']:
            raise ValueError('冻结分片索引发生变化')
        actual_runtime = runtime(value)
        write_json(location / 'runtime.json', actual_runtime)
        connection = sqlite3.connect('file:' + value['index'] + '?mode=ro&immutable=1', uri=True,
            check_same_thread=False)
        connection.row_factory = sqlite3.Row
        inputs = iter(input_rows(connection, shard))
        sequence, previous, committed = 0, None, 0
        for batch in commits(location, campaign_sha):
            for row in batch['records']:
                entry, original = next(inputs)
                if (row['idx'], row['uid'], row['input_sha256']) != (entry['idx'], entry['uid'], entry['sha256']):
                    raise ValueError('分片断点与冻结原题不同')
                if any(row[key] != target for key, target in measure(row, row['logits']).items()):
                    raise ValueError('分片断点NLL复算不同')
                committed += 1
            sequence += 1
            previous = digest(batch)
        restored, started, last_commit = committed, time.monotonic(), time.monotonic()
        pending, stop_requested = [], False
        sampling_stopped = threading.Event()

        def stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def progress(state):
            write_json(location / 'progress.json', {'state': state, 'shard': shard, 'pid': os.getpid(),
                'expected': definition['rows'], 'committed': committed, 'restored': restored,
                'new_predictions': committed - restored, 'elapsed_seconds': time.monotonic() - started,
                'campaign_sha256': campaign_sha, 'updated_at': now()})

        def commit():
            nonlocal sequence, previous, committed, last_commit
            if pending:
                batch = {'sequence': sequence, 'identity_sha256': campaign_sha, 'previous_sha256': previous,
                    'records_sha256': digest(pending), 'records': pending}
                path = location / f'{sequence:08d}.json'
                if path.exists():
                    raise FileExistsError(path)
                write_json(path, batch)
                previous = digest(batch)
                sequence += 1
                committed += len(pending)
                pending.clear()
                last_commit = time.monotonic()
                progress('running')

        progress('loading_model')
        sampler = threading.Thread(target=telemetry, args=(location, sampling_stopped), daemon=True)
        sampler.start()
        model = scoring_model(value['model_config'], 'cuda:0')
        windows = iter(raw_windows(inputs))

        def prepare_next():
            window = next(windows, None)
            return None if window is None else encode_window(model.tokenizer, window, value['model_config']['max_input_tokens'])

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(prepare_next)
            while not stop_requested:
                encoded = future.result()
                if encoded is None:
                    break
                future = pool.submit(prepare_next)
                output = score_window(model, encoded, digest(value['execution']))
                for row in output:
                    row['fleet_campaign_sha256'] = campaign_sha
                    row['fleet_shard'] = shard
                pending.extend(output)
                if len(pending) >= PROFILE['commit_rows'] or time.monotonic() - last_commit >= 30:
                    commit()
            future.cancel()
        commit()
        sampling_stopped.set()
        sampler.join(timeout=15)
        connection.close()
        if not stop_requested and committed != definition['rows']:
            raise ValueError('分片结果数量未覆盖冻结任务')
        progress('interrupted' if stop_requested else 'complete')
        if not stop_requested:
            write_json(location / 'result.json', {'status': 'complete', 'rows': committed,
                'restored': restored, 'campaign_sha256': campaign_sha, 'runtime': actual_runtime})
        return 143 if stop_requested else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--admission', action='store_true')
    args = parser.parse_args()
    value = read_json(args.manifest)
    from training.data.difficulty.storage import scoring_outputs
    value = scoring_outputs(value)
    if args.admission:
        admission(value)
    else:
        raise SystemExit(worker(value, args.manifest, args.shard))


if __name__ == '__main__':
    main()
