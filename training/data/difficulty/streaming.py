from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from training.data.catalog import source_manifest
from training.data.storage import source_data_path

from .inputs import encoded_lengths, normalize, source_identity
from .nll import measure
from .runner import commits, load_baseline, predict, runtime_identity
from .storage import digest, file_sha, read_json, write_json


def folder(config):
    return Path(config['output_dir']) / 'annotation'


def identity(config):
    proof = read_json(config['baseline']['proof'])
    base = Path(config['baseline']['base'])
    files = {}
    for name in proof['base_sha256']:
        value = (base / name).stat()
        files[name] = {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns, 'ctime_ns': value.st_ctime_ns}
    return {'config': config, 'manifest_sha256': file_sha(config['manifest']),
        'baseline_proof_sha256': file_sha(config['baseline']['proof']), 'model_files': files,
        'source_sha256': source_identity(), 'rows': read_json(config['manifest'])['training_rows']}


def records(config, rank):
    manifest = source_manifest(config['manifest'])
    grouped = {}
    for item in manifest['sources']:
        grouped.setdefault(item['path'], []).append(item)
    index = 0
    seen = set()
    for path, sources in grouped.items():
        path = str(source_data_path(path))
        checksum = hashlib.sha256()
        counts = Counter()
        with Path(path).open('rb', buffering=4 * 1024 * 1024) as stream:
            while True:
                offset = stream.tell()
                raw = stream.readline()
                if not raw:
                    break
                checksum.update(raw)
                original = json.loads(raw)
                matches = [item for item in sources if all(original.get(key) == value
                    for key, value in item.get('record_filter', {}).items())]
                if not matches:
                    continue
                if len(matches) != 1:
                    raise ValueError('原题匹配多个来源')
                item = matches[0]
                uid = digest([item['dataset'], str(original['id'])])
                if uid in seen:
                    raise ValueError('原始决策 ID 重复')
                seen.add(uid)
                counts[item['dataset']] += 1
                if index % len(config['devices']) == rank:
                    metadata = original.get('metadata', {})
                    task = metadata.get('question_id', metadata.get('native_task', original.get('task_id', 'all')))
                    yield {'idx': index, 'uid': uid, 'id': str(original['id']),
                        'source': item['dataset'], 'domain': item['domain'], 'task': str(task),
                        'kind': original['kind'], 'k': len(original['options']), 'path': path,
                        'offset': offset, 'size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}, original
                index += 1
        if checksum.hexdigest() != sources[0]['sha256']:
            raise ValueError('原始训练文件 SHA256 不同：' + path)
        if any(counts[item['dataset']] != item['train_rows'] for item in sources):
            raise ValueError('来源题数不同：' + path)
    if index != manifest['training_rows']:
        raise ValueError('全量原题数量不同')


def worker(config, rank):
    root = folder(config)
    bound = read_json(root / 'identity.json')
    if bound != identity(config):
        raise ValueError('标注运行身份不同')
    location = root / 'workers' / f'{rank:03d}'
    location.mkdir(parents=True, exist_ok=True)
    with (location / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = iter(records(config, rank))
        sequence, previous, committed = 0, None, 0
        for batch in commits(location, digest(bound)):
            for saved in batch['records']:
                entry, original = next(inputs)
                if (saved['uid'] != entry['uid'] or saved['idx'] != entry['idx']
                        or saved['input_sha256'] != entry['sha256']):
                    raise ValueError('已提交结果与原题不同')
                if any(saved[key] != value for key, value in measure(normalize(original), saved['logits']).items()):
                    raise ValueError('已保存 NLL 与原始标签不同')
                committed += 1
            sequence += 1
            previous = digest(batch)
        restored = committed
        began = time.monotonic()
        last_commit = began
        pending = []
        stopped = False
        model = None

        def stop(signum, frame):
            nonlocal stopped
            stopped = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def progress(state):
            write_json(location / 'progress.json', {'state': state, 'rank': rank, 'pid': os.getpid(),
                'committed': committed, 'restored': restored, 'new_predictions': committed - restored,
                'elapsed_seconds': time.monotonic() - began,
                'updated_at': datetime.now(timezone.utc).isoformat()})

        def commit():
            nonlocal sequence, previous, committed, last_commit
            if pending:
                value = {'sequence': sequence, 'identity_sha256': digest(bound),
                    'previous_sha256': previous, 'records_sha256': digest(pending), 'records': pending}
                destination = location / f'{sequence:08d}.json'
                if destination.exists():
                    raise FileExistsError(destination)
                write_json(destination, value)
                previous = digest(value)
                committed += len(pending)
                sequence += 1
                pending.clear()
                last_commit = time.monotonic()
                progress('running')

        progress('loading_model')
        for entry, original in inputs:
            if stopped:
                break
            if model is None:
                actual = runtime_identity(config['devices'][rank])
                runtime_path = location / 'runtime.json'
                if runtime_path.exists() and read_json(runtime_path) != actual:
                    raise ValueError('恢复后的运行依赖或设备不同')
                write_json(runtime_path, actual)
                model = load_baseline(config, config['devices'][rank])
            if stopped:
                break
            entry['tokens'], entry['total_tokens'] = encoded_lengths(model.tokenizer, normalize(original))
            pending.append(predict(model, entry))
            if len(pending) >= config['commit_rows'] or time.monotonic() - last_commit >= 30:
                commit()
        commit()
        progress('interrupted' if stopped else 'complete')
        return 143 if stopped else 0


def summarize(config):
    root = folder(config)
    bound = read_json(root / 'identity.json')
    count = 0
    groups = defaultdict(lambda: {'rows': 0, 'nll_sum': 0.0})
    pending = root / 'difficulty.jsonl.pending'
    with pending.open('w') as stream:
        for rank in range(len(config['devices'])):
            expected = rank
            for batch in commits(root / 'workers' / f'{rank:03d}', digest(bound)):
                for row in batch['records']:
                    if row['idx'] != expected:
                        raise ValueError('标注原题序号不连续')
                    expected += len(config['devices'])
                    calculated = measure(row, row['logits'])
                    if any(row[key] != value for key, value in calculated.items()):
                        raise ValueError('最终 NLL 复算不同')
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    count += 1
                    for key in ('source/' + row['source_id'], 'domain/' + row['domain'],
                                'supervision/' + row['supervision']):
                        groups[key]['rows'] += 1
                        groups[key]['nll_sum'] += row['nll']
            if expected < bound['rows']:
                raise ValueError('设备标注覆盖不完整')
        if count != bound['rows']:
            raise ValueError('最终标注数量不同')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, root / 'difficulty.jsonl')
    for value in groups.values():
        value['mean_nll'] = value['nll_sum'] / value['rows']
    write_json(root / 'summary.json', {'status': 'complete', 'rows': count, 'groups': dict(groups),
        'identity_sha256': digest(bound), 'output_sha256': file_sha(root / 'difficulty.jsonl')})


def run(config, configuration):
    root = folder(config)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        actual = identity(config)
        identity_path = root / 'identity.json'
        if identity_path.exists() and read_json(identity_path) != actual:
            raise ValueError('标注模型、配置或源码发生变化')
        write_json(identity_path, actual)
        children, logs = [], []
        stopping = False

        def stop(signum, frame):
            nonlocal stopping
            stopping = True
            for child in children:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        for rank in range(len(config['devices'])):
            log = (root / f'worker-{rank:03d}.log').open('a')
            logs.append(log)
            children.append(subprocess.Popen([sys.executable, '-u', '-m', 'training.data.difficulty',
                'annotate', '--config', str(configuration), '--rank', str(rank)], stdout=log, stderr=subprocess.STDOUT))
        write_json(root / 'job.json', {'pid': os.getpid(), 'worker_pids': [item.pid for item in children],
            'config': str(configuration), 'identity_sha256': digest(actual)})
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children) and not stopping:
                stop(signal.SIGTERM, None)
            time.sleep(1)
        codes = [child.returncode for child in children]
        for log in logs:
            log.close()
        write_json(root / 'worker-exits.json', {'exit_codes': codes})
        if any(code != 0 for code in codes):
            raise RuntimeError('标注工作进程退出：' + str(codes))
        summarize(config)


def status(config):
    root = folder(config)
    progress = [read_json(path) for path in sorted((root / 'workers').glob('*/progress.json'))]
    return {'expected_rows': read_json(config['manifest'])['training_rows'],
            'committed_rows': sum(row['committed'] for row in progress), 'workers': progress}
