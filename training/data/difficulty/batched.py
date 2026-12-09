import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import islice
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import CausalBias

from core.api import candidate_prompts
from core.prefix_cache import common_prefix, eligible_prefix, prefill_hybrid, score_hybrid_branches
from .inputs import encoded_lengths, normalize, source_identity
from .nll import measure
from .runner import commits, load_baseline, predict, runtime_identity
from .storage import digest, file_sha, load_config, read_json, write_json
from .streaming import folder as original_folder, identity, records, summarize


PROFILE = {'version': 1, 'window_rows': 1024, 'window_bytes': 8388608,
    'padded_tokens': 65536, 'max_sequences': 256, 'commit_rows': 256,
    'allow_bf16_reduced_precision_reduction': False, 'allow_tf32': False,
    'cudnn_sdpa': False, 'backbone_dtype': 'float32', 'attention_dtype': 'bfloat16',
    'causal_right_padding': True, 'length_buckets': 'padded'}

torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.enable_cudnn_sdp(False)


def folder(config):
    return Path(config['output_dir']) / 'batched/annotation'


def stable_attention(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    dtype = query.dtype
    if isinstance(attention_mask, CausalBias):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            output = torch.nn.functional.scaled_dot_product_attention(
                query.to(torch.bfloat16), key.to(torch.bfloat16), value.to(torch.bfloat16),
                attn_mask=attention_mask, scale=kwargs.get('scaling'),
                enable_gqa=query.shape[1] != key.shape[1])
        return output.transpose(1, 2).contiguous().to(dtype), None
    mask = attention_mask
    if mask is not None and mask.is_floating_point():
        mask = mask.to(torch.bfloat16)
    output, weights = sdpa_attention_forward(module, query.to(torch.bfloat16),
        key.to(torch.bfloat16), value.to(torch.bfloat16), mask, **kwargs)
    return output.to(dtype), weights


def scoring_model(config, device, *, local_model=None):
    from transformers import AttentionInterface
    from training.runtime.model_parallel import configure_inference_chunking

    model = load_baseline(config, device, local_model=local_model)
    model.backbone.to(dtype=getattr(torch, PROFILE['backbone_dtype']))
    AttentionInterface.register('stable_projection_sdpa', stable_attention)
    model.backbone.set_attn_implementation('stable_projection_sdpa')
    configure_inference_chunking(model.backbone.config)
    return model


def execution(config):
    identity_path = original_folder(config) / 'identity.json'
    if not identity_path.exists():
        write_json(identity_path, identity(config))
    bound = read_json(identity_path)
    current = identity(config)
    for key, value in bound.items():
        # 原预测保留原始源码身份，批量实现由当前执行回执记录。
        if key != 'source_sha256' and current[key] != value:
            raise ValueError('冻结标注模型、输入或配置发生变化：' + key)
    return {'protocol': 'difficulty-cross-question-v1', 'original_identity_sha256': digest(bound),
        'profile': PROFILE, 'source_sha256': source_identity()}


def raw_windows(inputs):
    window, size = [], 0
    for entry, original in inputs:
        cost = entry['size'] * (1 if original['kind'] == 'noul' else len(original['options']))
        if window and (len(window) >= PROFILE['window_rows'] or size + cost > PROFILE['window_bytes']):
            yield window
            window, size = [], 0
        window.append((entry, original))
        size += cost
    if window:
        yield window


def encode_window(tokenizer, window, max_tokens):
    entries, originals, prompts, owners = [], [], [], []
    for position, (entry, original) in enumerate(window):
        normalized = normalize(original)
        entries.append(dict(entry))
        originals.append(normalized)
        candidates = candidate_prompts(normalized)
        for candidate, prompt in enumerate(candidates):
            prompts.append(tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
            owners.append((position, candidate))
    encoded = tokenizer(prompts, add_special_tokens=True, padding=False, truncation=False)
    features = [{name: column[index] for name, column in encoded.items()} for index in range(len(prompts))]
    lengths = [len(value['input_ids']) for value in features]
    if max(lengths) > max_tokens:
        raise ValueError('完整候选输入超过原生窗口')
    per_record = [[] for _ in entries]
    for (position, candidate), length in zip(owners, lengths, strict=True):
        per_record[position].append(length)
    for entry, values in zip(entries, per_record, strict=True):
        entry['tokens'], entry['total_tokens'] = max(values), sum(values)
    return entries, originals, features, owners, lengths


def result(entry, original, logits, seconds, rows, forwards, execution_sha):
    measured = measure(original, logits)
    if not math.isfinite(measured['nll']) or measured['nll'] < -1e-12:
        raise ValueError('批量标注NLL无效')
    return {'idx': entry['idx'], 'uid': entry['uid'], 'id': entry['id'],
        'source_id': entry['source'], 'domain': entry['domain'], 'task_id': entry['task'],
        'kind': entry['kind'], 'candidate_count': entry['k'], 'answer_keys': original['answer_keys'],
        'target': original['target'], 'labels': original['labels'],
        **({'input_sha256': entry['sha256']} if 'sha256' in entry else {'input_offset': entry['offset']}),
        'input_tokens': entry['tokens'], 'total_input_tokens': entry['total_tokens'], 'logits': logits,
        'inference_seconds': seconds / rows, 'timing_scope': 'window_seconds_per_decision',
        'inference_window_rows': rows, 'physical_forwards': forwards, 'temperature': 1.0,
        'truncation': False, 'candidate_token_budget': PROFILE['padded_tokens'],
        **({'execution_sha256': execution_sha} if execution_sha is not None else {}), **measured}


def score_window(model, encoded, execution_sha, *, prefix_sources=(), prefix_recheck=True, group_prefix=False):
    entries, originals, features, owners, lengths = encoded
    if group_prefix:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

        group_block_tokens = Qwen3_5GatedDeltaNet.forward.jev_chunk_tokens
    candidates = {}
    for index, (position, _) in enumerate(owners):
        if entries[position]['source'] in prefix_sources:
            candidates.setdefault(position, []).append(features[index]['input_ids'])
    prefixes = {position: prefix for position, ids in candidates.items()
                if (prefix := eligible_prefix(ids))}
    groups = {}
    for position in prefixes:
        entry = entries[position]
        key = (entry['source'], entry.get('group_id', position)) if group_prefix else position
        groups.setdefault(key, []).append(position)
    ordered = sorted(
        (index for index, (position, _) in enumerate(owners)
         if prefix_recheck or position not in prefixes),
        key=lengths.__getitem__,
    )
    batches, pending, longest = [], [], 0
    for index in ordered:
        maximum = max(longest, lengths[index])
        # 按候选长度排序，在 token 预算内合批。
        if pending and (len(pending) >= PROFILE['max_sequences']
                or (PROFILE['length_buckets'] == 'exact' and lengths[index] != longest)
                or maximum * (len(pending) + 1) > PROFILE['padded_tokens']):
            batches.append(pending)
            pending, longest = [], 0
        pending.append(index)
        longest = max(longest, lengths[index])
    if pending:
        batches.append(pending)
    values = [[None] * (1 if row['kind'] == 'noul' else len(row['options'])) for row in originals]
    began = time.perf_counter()
    forwards = 0
    recheck = set()
    rechecked_tokens = [0] * len(entries)
    reused_group_tokens = [0] * len(entries)
    with torch.inference_mode():
        for positions in groups.values():
            shared = 0
            if len(positions) > 1:
                shared = common_prefix([candidates[position][0][:prefixes[position]] for position in positions])
                # 在原线性注意力的完整分段后分支，保持后续计算的分段边界。
                shared -= shared % group_block_tokens
            prefill = None
            if shared >= 2048:
                prefill = shared, prefill_hybrid(model, candidates[positions[0]][0][:shared])
                forwards += 1
                for position in positions[1:]:
                    reused_group_tokens[position] = shared
            for position in positions:
                scores, calls = score_hybrid_branches(model, candidates[position], prefixes[position],
                                                      PROFILE['max_sequences'], shared_prefill=prefill)
                values[position] = scores.float().cpu().tolist()
                forwards += calls
                if not prefix_recheck:
                    continue
                logits = values[position]
                if originals[position]['kind'] == 'multi-choice':
                    boundary = [i for i, value in enumerate(logits) if abs(value) <= 0.08]
                else:
                    top = max(logits)
                    close = [i for i, value in enumerate(logits) if top - value <= 0.16]
                    boundary = close if len(close) > 1 else []
                recheck.update((position, i) for i in boundary)
            del prefill
        for indices in batches:
            # 临界候选沿用原始批次的成员、形状和末位索引，以保持阈值判定。
            if all(owners[i][0] in prefixes and owners[i] not in recheck for i in indices):
                continue
            tensor_inputs = model.tokenizer.pad([features[index] for index in indices],
                padding=True, return_tensors='pt')
            flattened = model.score_encoded_candidates(tensor_inputs,
                causal_right_padding=PROFILE['causal_right_padding']).float().cpu().tolist()
            if len(flattened) != len(indices):
                raise ValueError('批量候选分数数量不同')
            forwards += 1
            for index, value in zip(indices, flattened, strict=True):
                position, candidate = owners[index]
                if position in prefixes:
                    rechecked_tokens[position] += lengths[index]
                values[position][candidate] = value
    elapsed = time.perf_counter() - began
    output = []
    for position, (entry, original, scores) in enumerate(zip(entries, originals, values, strict=True)):
        if any(value is None for value in scores):
            raise ValueError('批量评分遗漏原始候选')
        logits = [0.0, scores[0]] if original['kind'] == 'noul' else scores
        row = result(entry, original, logits, elapsed, len(entries), forwards, execution_sha)
        if prefix_sources:
            row['shared_prefix_tokens'] = prefixes.get(position, 0)
            row['avoided_prefix_tokens'] = row['shared_prefix_tokens'] * (len(scores) - 1)
            row['rechecked_input_tokens'] = rechecked_tokens[position]
            row['prefix_recheck'] = prefix_recheck
        if group_prefix:
            row['reused_group_prefix_tokens'] = reused_group_tokens[position]
        output.append(row)
    return output


def worker(config, rank):
    root = folder(config)
    receipt = read_json(root / 'executions/cross-question-v1.json')
    if receipt != execution(config):
        raise ValueError('批量执行代码或配置身份不同')
    bound = read_json(root / 'identity.json')
    location = root / 'workers' / f'{rank:03d}'
    location.mkdir(parents=True, exist_ok=True)
    with (location / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = iter(records(config, rank))
        sequence, previous, committed = 0, None, 0
        for batch in commits(location, digest(bound)):
            for saved in batch['records']:
                entry, original = next(inputs)
                if (saved['uid'], saved['idx'], saved['input_sha256']) != (entry['uid'], entry['idx'], entry['sha256']):
                    raise ValueError('断点结果与原始题目不同')
                if any(saved[key] != value for key, value in measure(normalize(original), saved['logits']).items()):
                    raise ValueError('断点结果NLL复算不同')
                committed += 1
            sequence += 1
            previous = digest(batch)
        restored, began, last_commit = committed, time.monotonic(), time.monotonic()
        stopped, pending = False, []

        def stop(signum, frame):
            nonlocal stopped
            stopped = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def progress(state):
            write_json(location / 'progress.json', {'state': state, 'rank': rank, 'pid': os.getpid(),
                'committed': committed, 'restored': restored, 'new_predictions': committed - restored,
                'elapsed_seconds': time.monotonic() - began, 'execution_sha256': digest(receipt),
                'updated_at': datetime.now(timezone.utc).isoformat()})

        def commit():
            nonlocal sequence, previous, committed, last_commit
            if pending:
                value = {'sequence': sequence, 'identity_sha256': digest(bound), 'previous_sha256': previous,
                    'execution_sha256': digest(receipt), 'records_sha256': digest(pending), 'records': pending}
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
        actual_runtime = runtime_identity(config['devices'][rank])
        if (location / 'runtime.json').exists() and read_json(location / 'runtime.json') != actual_runtime:
            raise ValueError('批量恢复后的运行依赖或设备不同')
        write_json(location / 'runtime.json', actual_runtime)
        model = scoring_model(config, config['devices'][rank])
        windows = iter(raw_windows(inputs))

        def prepare_next():
            window = next(windows, None)
            return None if window is None else encode_window(model.tokenizer, window, config['max_input_tokens'])

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(prepare_next)
            while not stopped:
                encoded = future.result()
                if encoded is None:
                    break
                future = pool.submit(prepare_next)
                pending.extend(score_window(model, encoded, digest(receipt)))
                if len(pending) >= PROFILE['commit_rows'] or time.monotonic() - last_commit >= 30:
                    commit()
            future.cancel()
        commit()
        progress('interrupted' if stopped else 'complete')
        return 143 if stopped else 0


def select_real_cases(config, count=128):
    benchmark = list(islice(records(config, 0), count))
    if not benchmark:
        raise ValueError('批量验证的训练数据为空')
    return benchmark, []


def verify(config, rows=128):
    receipt = execution(config)
    model = scoring_model(config, config['devices'][0])
    benchmark, cases = select_real_cases(config, rows)
    all_cases = benchmark + cases
    reference = []
    for entry, original in all_cases:
        entry['tokens'], entry['total_tokens'] = encoded_lengths(model.tokenizer, normalize(original))
        reference.append(predict(model, entry))
    actual = score_window(model, encode_window(model.tokenizer, all_cases, config['max_input_tokens']), digest(receipt))
    diagnostics = [{'id': old['id'], 'source': old['source_id'],
        'old_logits': old['logits'], 'new_logits': new['logits'],
        'old_correct': old['correct'], 'new_correct': new['correct'],
        'nll_difference': new['nll'] - old['nll']}
        for old, new in zip(reference, actual, strict=True)]
    write_json(Path(config['output_dir']) / 'verification/batch-numerics.json', diagnostics)
    differences, changes = [], []
    for expected, observed in zip(reference, actual, strict=True):
        torch.testing.assert_close(torch.tensor(observed['logits']), torch.tensor(expected['logits']), atol=0.08, rtol=0.01)
        delta = max(abs(a - b) for a, b in zip(expected['logits'], observed['logits'], strict=True))
        if observed['correct'] != expected['correct']:
            changes.append(expected['id'])
        differences.append({'source': expected['source_id'], 'id': expected['id'],
            'tokens': expected['input_tokens'], 'kind': expected['kind'], 'supervision': expected['supervision'],
            'candidate_count': expected['candidate_count'], 'max_abs_logit_difference': delta,
            'nll_difference': observed['nll'] - expected['nll']})
    if changes:
        raise ValueError('真实验证题目批量前后的correct发生变化：' + str(changes))
    # 相同真实短题预热后，对比完整逐题路径与批量路径。
    score_window(model, encode_window(model.tokenizer, benchmark, config['max_input_tokens']), digest(receipt))
    began = time.perf_counter()
    for entry, original in benchmark:
        encoded_lengths(model.tokenizer, normalize(original))
        predict(model, entry)
    serial_seconds = time.perf_counter() - began
    began = time.perf_counter()
    score_window(model, encode_window(model.tokenizer, benchmark, config['max_input_tokens']), digest(receipt))
    batched_seconds = time.perf_counter() - began
    prefix = {}
    for rank in range(len(config['devices'])):
        for path in sorted((original_folder(config) / 'workers' / f'{rank:03d}').glob('[0-9]*.json')):
            prefix[str(path.relative_to(original_folder(config)))] = file_sha(path)
    acceptance = {'status': 'passed', 'execution': receipt, 'execution_sha256': digest(receipt),
        'cases': differences, 'correct_changes': changes, 'serial_seconds': serial_seconds,
        'batched_seconds': batched_seconds, 'speedup': serial_seconds / batched_seconds,
        'benchmark_rows': len(benchmark), 'preserved_batches': prefix}
    write_json(Path(config['output_dir']) / 'verification/batched-acceptance.json', acceptance)
    write_json(folder(config) / 'executions/cross-question-v1.json', receipt)
    print(json.dumps({key: value for key, value in acceptance.items() if key not in ('cases', 'preserved_batches', 'execution')}, ensure_ascii=False), flush=True)


def run(config, configuration):
    root = folder(config)
    receipt = execution(config)
    acceptance = read_json(Path(config['output_dir']) / 'verification/batched-acceptance.json')
    if acceptance['status'] != 'passed' or acceptance['execution'] != receipt:
        raise ValueError('批量运行要求对应源码的真实验证结果')
    for name, checksum in acceptance['preserved_batches'].items():
        if file_sha(original_folder(config) / name) != checksum:
            raise ValueError('已保存预测批次字节发生变化')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(root / 'identity.json', read_json(original_folder(config) / 'identity.json'))
        children, logs = [], []

        def stop(signum, frame):
            for child in children:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        for rank in range(len(config['devices'])):
            location = root / 'workers' / f'{rank:03d}'
            location.mkdir(parents=True, exist_ok=True)
            for path in sorted((original_folder(config) / 'workers' / f'{rank:03d}').glob('[0-9]*.json')):
                destination = location / path.name
                if not destination.exists():
                    os.link(path, destination)
            log = (root / f'worker-{rank:03d}.log').open('a')
            logs.append(log)
            children.append(subprocess.Popen([sys.executable, '-u', '-m', __spec__.name,
                '--config', str(configuration), '--action', 'worker', '--rank', str(rank),
                '--padded-tokens', str(PROFILE['padded_tokens']),
                '--max-sequences', str(PROFILE['max_sequences']),
                '--backbone-dtype', PROFILE['backbone_dtype'],
                '--length-buckets', PROFILE['length_buckets']], stdout=log, stderr=subprocess.STDOUT))
        write_json(root / 'job.json', {'pid': os.getpid(), 'worker_pids': [child.pid for child in children],
            'config': str(configuration), 'identity_sha256': receipt['original_identity_sha256'],
            'execution_sha256': digest(receipt), 'profile': PROFILE})
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                stop(signal.SIGTERM, None)
            time.sleep(1)
        codes = [child.returncode for child in children]
        for log in logs:
            log.close()
        write_json(root / 'worker-exits.json', {'exit_codes': codes})
        if any(code != 0 for code in codes):
            raise RuntimeError('批量标注工作进程退出：' + str(codes))
        summarize({**config, 'output_dir': str(Path(config['output_dir']) / 'batched')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--action', choices=('verify', 'run', 'worker', 'status'), required=True)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--padded-tokens', type=int, default=PROFILE['padded_tokens'])
    parser.add_argument('--max-sequences', type=int, default=PROFILE['max_sequences'])
    parser.add_argument('--backbone-dtype', choices=('float32', 'bfloat16'), default=PROFILE['backbone_dtype'])
    parser.add_argument('--verification-rows', type=int, default=128)
    parser.add_argument('--length-buckets', choices=('padded', 'exact'), default=PROFILE['length_buckets'])
    args = parser.parse_args()
    if min(args.padded_tokens, args.max_sequences, args.verification_rows) < 1:
        parser.error('批量预算和验证数量必须为正整数')
    PROFILE.update(padded_tokens=args.padded_tokens, max_sequences=args.max_sequences,
        backbone_dtype=args.backbone_dtype, length_buckets=args.length_buckets)
    config = load_config(args.config)
    if args.action != 'status':
        from .storage import scoring_outputs
        config = scoring_outputs(config)
    if args.action == 'verify':
        verify(config, args.verification_rows)
    elif args.action == 'status':
        progress = [read_json(path) for path in sorted((folder(config) / 'workers').glob('*/progress.json'))]
        print(json.dumps({'expected_rows': read_json(config['manifest'])['training_rows'],
            'committed_rows': sum(row['committed'] for row in progress), 'workers': progress}, ensure_ascii=False))
    elif args.action == 'run':
        run(config, args.config.resolve())
    else:
        if args.rank is None or not 0 <= args.rank < len(config['devices']):
            parser.error('批量工作进程必须提供有效设备序号')
        raise SystemExit(worker(config, args.rank))


if __name__ == '__main__':
    main()
