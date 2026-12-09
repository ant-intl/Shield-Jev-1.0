from collections import defaultdict
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from .inputs import baseline_identity, database, prepared_identity, read_record
from .nll import measure
from .storage import digest, file_sha, read_json, write_json


def local_baseline(config):
    from training.runtime.environment import stage_local_model
    source = Path(config['baseline']['base']).resolve()
    cache = Path(os.environ.get('SHIELD_JEV_MODEL_CACHE', '/var/cache/shield-jev/models'))
    base = cache / (source.name + '-' + digest(str(source))[:12])
    stage_local_model(source, base)
    print(f'加载本地模型：{base}', flush=True)
    return base


def load_baseline(config, device, *, local_model=None):
    base = Path(local_model) if local_model is not None else local_baseline(config)
    import torch
    from safetensors import safe_open
    from training.methods.shield_jev import ShieldJevModel as DecisionModel
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    from training.methods.shield_jev.runtime import install_kernels
    install_kernels(inference_only=True)
    model = DecisionModel(str(base), revision=None, device=device, lora_rank=0,
        max_length=config['max_input_tokens'], candidate_token_budget=config['candidate_token_budget'])
    model.requires_grad_(False)
    model.eval()
    from training.runtime.model_parallel import configure_inference_chunking
    model.optimization = configure_inference_chunking(model.backbone.config)
    model.eval_prefix_cache = False
    tokenizer = model.tokenizer
    yes, no = [tokenizer.encode(word, add_special_tokens=False) for word in ('Yes', 'No')]
    if len(yes) != 1 or len(no) != 1:
        raise ValueError('原始 Yes/No 必须为单个 token')
    architecture = read_json(base / 'config.json')
    tensor_name = ('model.language_model.embed_tokens.weight'
        if architecture['tie_word_embeddings'] else 'lm_head.weight')
    index = read_json(base / 'model.safetensors.index.json')
    with safe_open(base / index['weight_map'][tensor_name], framework='pt') as stream:
        rows = stream.get_slice(tensor_name)
        expected = (rows[yes[0]:yes[0] + 1][0].to(torch.bfloat16)
                    - rows[no[0]:no[0] + 1][0].to(torch.bfloat16)).float().unsqueeze(0)
    if (not torch.equal(expected, model.head.weight.detach().cpu())
            or torch.count_nonzero(model.head.bias).item() != 0 or model.lora_rank != 0):
        raise ValueError('加载后的 baseline 判定头或零更新身份不同')
    return model


def runtime_identity(device):
    import torch
    return {'python': sys.version, 'torch': torch.__version__, 'device': torch.cuda.get_device_name(device),
            'packages': {name: version(name) for name in
                         ('transformers', 'fla-core', 'triton', 'safetensors', 'tokenizers')}}


def predict(model, entry):
    import torch
    record = read_record(entry)
    torch.cuda.synchronize()
    began = time.monotonic()
    with torch.inference_mode():
        logits = model([record])[0].detach().float().cpu().tolist()
    torch.cuda.synchronize()
    result = measure(record, logits)
    if not math.isfinite(result['nll']) or result['nll'] < -1e-12:
        raise ValueError('逐题 NLL 无效')
    return {'idx': entry['idx'], 'uid': entry['uid'], 'id': entry['id'],
            'source_id': entry['source'], 'domain': entry['domain'], 'task_id': entry['task'],
            'kind': entry['kind'], 'candidate_count': entry['k'],
            'answer_keys': record['answer_keys'], 'target': record['target'], 'labels': record['labels'],
            'input_sha256': entry['sha256'], 'input_tokens': entry['tokens'],
            'total_input_tokens': entry['total_tokens'], 'logits': logits,
            'inference_seconds': time.monotonic() - began, 'temperature': 1.0,
            'truncation': False, 'candidate_token_budget': model.candidate_token_budget, **result}


def commits(folder, identity_sha):
    previous = None
    for sequence, path in enumerate(sorted(Path(folder).glob('[0-9]*.json'))):
        value = read_json(path)
        if (path.stem != f'{sequence:08d}' or value['sequence'] != sequence
                or value['identity_sha256'] != identity_sha or value['previous_sha256'] != previous
                or not value['records'] or value['records_sha256'] != digest(value['records'])):
            raise ValueError('已保存标注批次的连续性或身份不同：' + str(path))
        previous = digest(value)
        yield value


def worker(config, rank, *, verification=False, stop_after=None):
    identity = prepared_identity(config)
    identity_sha = digest(identity)
    output = Path(config['output_dir'])
    if verification:
        entries = read_json(output / 'verification/selection.json')['indices']
        folder = output / 'verification/worker'
    else:
        entries = None
        folder = output / 'workers' / f'{rank:03d}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        connection = database(output)
        if entries is None:
            cursor = connection.execute('SELECT * FROM records WHERE rank=? ORDER BY idx', (rank,))
        else:
            cursor = connection.execute('SELECT * FROM records WHERE idx IN (' + ','.join('?' for _ in entries)
                + ') ORDER BY idx', entries)
        sequence, previous, committed = 0, None, 0
        for batch in commits(folder, identity_sha):
            for saved in batch['records']:
                entry = cursor.fetchone()
                if (entry is None or saved['uid'] != entry['uid'] or saved['idx'] != entry['idx']
                        or saved['input_sha256'] != entry['sha256']):
                    raise ValueError('已保存结果与当前原题分配不同')
                original = read_record(entry)
                recalculated = measure(original, saved['logits'])
                if any(saved[key] != value for key, value in recalculated.items()):
                    raise ValueError('已保存 NLL 与原始标签不同')
                committed += 1
            sequence += 1
            previous = digest(batch)
        restored = committed
        began = time.monotonic()
        interrupted = False
        model = None
        pending = []
        last_commit = time.monotonic()

        def interrupt(signum, frame):
            nonlocal interrupted
            interrupted = True

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)

        def progress(state):
            write_json(folder / 'progress.json', {'state': state, 'rank': rank, 'pid': os.getpid(),
                'committed': committed, 'restored': restored, 'new_predictions': committed - restored,
                'elapsed_seconds': time.monotonic() - began,
                'updated_at': datetime.now(timezone.utc).isoformat()})

        def commit():
            nonlocal sequence, previous, committed, last_commit
            if pending:
                value = {'sequence': sequence, 'identity_sha256': identity_sha,
                         'previous_sha256': previous, 'records_sha256': digest(pending), 'records': pending}
                destination = folder / f'{sequence:08d}.json'
                if destination.exists():
                    raise FileExistsError(destination)
                write_json(destination, value)
                previous = digest(value)
                sequence += 1
                committed += len(pending)
                pending.clear()
                last_commit = time.monotonic()
                progress('running')

        progress('loading_model')
        for entry in cursor:
            if interrupted:
                break
            if model is None:
                runtime = runtime_identity(config['devices'][rank])
                runtime_path = folder / 'runtime.json'
                if runtime_path.exists() and read_json(runtime_path) != runtime:
                    raise ValueError('恢复后的 Python、依赖版本或设备类型不同')
                write_json(runtime_path, runtime)
                model = load_baseline(config, config['devices'][rank])
            if interrupted:
                break
            pending.append(predict(model, entry))
            if (len(pending) >= config['commit_rows'] or time.monotonic() - last_commit >= 30
                    or (stop_after and committed + len(pending) - restored >= stop_after)):
                commit()
            if stop_after and committed - restored >= stop_after:
                interrupted = True
                break
        commit()
        progress('interrupted' if interrupted else 'complete')
        connection.close()
        return 143 if interrupted else 0


def verify(config):
    import torch
    import torch.nn.functional as F
    identity = prepared_identity(config)
    output = Path(config['output_dir'])
    folder = output / 'verification'
    folder.mkdir(parents=True, exist_ok=True)
    connection = database(output)
    selected = {row[0] for row in connection.execute('SELECT min(idx) FROM records GROUP BY source')}
    selected.update(row[0] for row in connection.execute('SELECT min(idx) FROM records GROUP BY supervision'))
    selected.update(row[0] for row in connection.execute('SELECT idx FROM records ORDER BY tokens DESC LIMIT 2'))
    selected.update(row[0] for row in connection.execute('SELECT idx FROM records ORDER BY k DESC LIMIT 2'))
    selection = {'indices': sorted(selected), 'rows': len(selected)}
    write_json(folder / 'selection.json', selection)
    model = load_baseline(config, config['devices'][0])
    reports = []
    for index in sorted(selected):
        entry = connection.execute('SELECT * FROM records WHERE idx=?', (index,)).fetchone()
        prediction = predict(model, entry)
        record = read_record(entry)
        logits = torch.tensor(prediction['logits'], dtype=torch.float64)
        if record['kind'] == 'multi-choice':
            reference = F.binary_cross_entropy_with_logits(logits, torch.tensor(record['target'], dtype=torch.float64)).item()
        elif record['target'] is None:
            positions = [i for i, key in enumerate(record['answer_keys']) if key in record['labels']]
            reference = -torch.logsumexp(logits.log_softmax(-1)[positions], 0).item()
        else:
            reference = -(torch.tensor(record['target'], dtype=torch.float64) * logits.log_softmax(-1)).sum().item()
        if not math.isclose(reference, prediction['nll'], abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError('独立 NLL 计算结果不同')
        # 使用真实原题比较不同候选分批预算，检查归一化覆盖全部候选。
        model.eval_prefix_cache = False
        previous_budget = model.candidate_token_budget
        model.candidate_token_budget = entry['tokens']
        with torch.inference_mode():
            independent = model([record])[0].detach().float().cpu()
        model.candidate_token_budget = previous_budget
        model.eval_prefix_cache = False
        actual = torch.tensor(prediction['logits'])
        difference = (independent - actual).abs().max().item()
        torch.testing.assert_close(independent, actual, atol=0.08, rtol=0.01)
        reports.append({'idx': index, 'id': entry['id'], 'source': entry['source'],
            'tokens': entry['tokens'], 'kind': entry['kind'], 'supervision': prediction['supervision'],
            'nll': prediction['nll'], 'reference_nll': reference, 'logits_max_abs_difference': difference})
        print(json.dumps({'event': 'verified_real_record', **reports[-1]}), flush=True)
    del model
    torch.cuda.empty_cache()
    connection.close()
    # 同一正式 worker 保存真实预测，退出后恢复并核验原有批次字节。
    if not (folder / 'resume-verification.json').exists():
        first = worker(config, 0, verification=True, stop_after=2)
        if first != 143:
            raise ValueError('真实恢复检查未产生中断状态')
        batches = {str(path): file_sha(path) for path in (folder / 'worker').glob('[0-9]*.json')}
        if worker(config, 0, verification=True) != 0:
            raise ValueError('真实恢复检查执行失败')
        if any(file_sha(path) != expected for path, expected in batches.items()):
            raise ValueError('恢复时已提交的预测批次发生变化')
        write_json(folder / 'resume-verification.json', {'status': 'passed', 'preserved_batches': batches})
    write_json(folder / 'acceptance.json', {'status': 'passed', 'identity_sha256': digest(identity),
        'rows': len(reports), 'records': reports, 'resume_verified': True})


def run(config, config_path):
    identity = prepared_identity(config)
    baseline_identity(config)
    acceptance = read_json(Path(config['output_dir']) / 'verification/acceptance.json')
    if acceptance['status'] != 'passed' or acceptance['identity_sha256'] != digest(identity):
        raise ValueError('正式标注要求对应运行身份的真实 PPU 验收')
    output = Path(config['output_dir'])
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        processes = []
        logs = []
        stopping = False

        def stop(signum, frame):
            nonlocal stopping
            stopping = True
            for child in processes:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        for rank in range(len(config['devices'])):
            log = (output / f'worker-{rank:03d}.log').open('a')
            logs.append(log)
            processes.append(subprocess.Popen([sys.executable, '-u', '-m', 'training.data.difficulty',
                'worker', '--config', str(config_path), '--rank', str(rank)], stdout=log, stderr=subprocess.STDOUT))
        write_json(output / 'job.json', {'pid': os.getpid(), 'worker_pids': [child.pid for child in processes],
            'config': str(config_path), 'identity_sha256': digest(identity),
            'started_at': datetime.now(timezone.utc).isoformat()})
        while any(child.poll() is None for child in processes):
            failures = [child.returncode for child in processes if child.poll() not in (None, 0)]
            if failures and not stopping:
                stop(signal.SIGTERM, None)
            time.sleep(1)
        for log in logs:
            log.close()
        codes = [child.returncode for child in processes]
        write_json(output / 'worker-exits.json', {'exit_codes': codes})
        if any(code != 0 for code in codes):
            raise RuntimeError('标注工作进程退出：' + str(codes))
        summarize(config)


def status(config):
    output = Path(config['output_dir'])
    identity_path = output / 'identity.json'
    expected = read_json(identity_path)['scope']['rows'] if identity_path.exists() else None
    workers = [read_json(path) for path in sorted((output / 'workers').glob('*/progress.json'))]
    return {'expected_rows': expected, 'committed_rows': sum(item['committed'] for item in workers),
            'workers': workers, 'preparation': read_json(output / 'preparation-progress.json')
                if (output / 'preparation-progress.json').exists() else None}


def summarize(config):
    identity = prepared_identity(config)
    output = Path(config['output_dir'])
    connection = database(output)
    expected = identity['scope']['rows']
    groups = defaultdict(lambda: {'rows': 0, 'nll_sum': 0.0, 'correct': 0, 'hard_rows': 0})
    pending = output / 'difficulty.jsonl.pending'
    count = 0
    with pending.open('w') as stream:
        for rank in range(len(config['devices'])):
            cursor = connection.execute('SELECT * FROM records WHERE rank=? ORDER BY idx', (rank,))
            for batch in commits(output / 'workers' / f'{rank:03d}', digest(identity)):
                for record in batch['records']:
                    entry = cursor.fetchone()
                    if entry is None or entry['uid'] != record['uid'] or entry['sha256'] != record['input_sha256']:
                        raise ValueError('汇总覆盖与冻结原题不同')
                    raw = read_record(entry)
                    if any(record[key] != value for key, value in measure(raw, record['logits']).items()):
                        raise ValueError('汇总中的 NLL 与原始监督不同')
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                    count += 1
                    for group in ('source/' + record['source_id'], 'domain/' + record['domain'],
                                  'supervision/' + record['supervision'], 'all'):
                        value = groups[group]
                        value['rows'] += 1
                        value['nll_sum'] += record['nll']
                        if record['correct'] is not None:
                            value['hard_rows'] += 1
                            value['correct'] += record['correct']
            if cursor.fetchone() is not None:
                raise ValueError('标注尚未覆盖全部原题')
        if count != expected:
            raise ValueError('最终标注总数不同')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, output / 'difficulty.jsonl')
    for value in groups.values():
        value['mean_nll'] = value['nll_sum'] / value['rows']
        value['accuracy'] = value['correct'] / value['hard_rows'] if value['hard_rows'] else None
    write_json(output / 'summary.json', {'status': 'complete', 'rows': count, 'groups': dict(groups),
        'identity_sha256': digest(identity), 'output_sha256': file_sha(output / 'difficulty.jsonl')})
    connection.close()
