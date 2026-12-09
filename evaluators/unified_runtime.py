import argparse
from array import array
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

from training.runtime.experiment_paths import experiment_output

from .unified_config import PROTOCOL, digest, file_sha, load_config, model_identity, source_identity, write_json
from .unified_data import inputs_identity, iter_inputs, scope
from .journal import native_input_index, prediction_key, reusable_predictions
from .native_transport import saved_candidate_transport
from .unified_metrics import GroupedMetrics, validate_prediction
from .prediction_commits import commit_values


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text())


def identity(config):
    excluded_overlength = []
    rows = list(iter_inputs(config, excluded_overlength=excluded_overlength))
    selected = {'rows': len(rows), 'datasets': dict(Counter(row['dataset'] for row in rows)),
                'sources': dict(Counter(row['source_id'] for row in rows)),
                'excluded_overlength_rows': len(excluded_overlength),
                'excluded_overlength': excluded_overlength}
    result = {'protocol': PROTOCOL, 'run_id': uuid4().hex, 'config': config, 'scope': selected,
              'layout': execution_layout(config, rows), 'models': {item['id']: item for item in config['models']}}
    if "reuse_from" in config:
        from .journal import unified_reuse_receipts
        result["reuse"] = unified_reuse_receipts(result)
    return result


def write_status(output, value):
    with (output / '.status.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_json(output / 'status.json', value, fsync=False)


def _row_char_length(row):
    compiled = row['compiled']
    state = compiled.get('state')
    question = compiled.get('question')
    options = compiled.get('options')
    if isinstance(state, str) and (question is None or isinstance(question, str)) and isinstance(options, list):
        if all(isinstance(opt, str) for opt in options):
            return max(1, len(state) + (len(question) if question else 0) + sum(len(opt) for opt in options))
    return max(1, len(json.dumps(compiled, ensure_ascii=False)))


def _state_group_digest(row, min_chars=3000):
    state = row['compiled'].get('state')
    if isinstance(state, str):
        if len(state) < min_chars:
            return None
        raw = state.encode('utf-8')
    else:
        text = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        if len(text) < min_chars:
            return None
        raw = text.encode('utf-8')
    return hashlib.blake2b(raw, digest_size=12).hexdigest()


def _scale_cost_by_options(config):
    for model in config.get('models', ()):
        if model.get('kind') != 'checkpoint':
            return True
        if model.get('multi_choice_mode') == 'option_noul':
            return True
        path = Path(model['path']) / 'model.json'
        if path.is_file():
            method = json.loads(path.read_text()).get('method', 'openjev')
            if method in ('openjev', 'independent_candidate_lora_nll_brier'):
                return True
    return False


def execution_layout(config, rows=None):
    rows = list(iter_inputs(config)) if rows is None else rows
    ranks = len(config['devices'])
    scale_opts = _scale_cost_by_options(config)

    def cost(row):
        chars = _row_char_length(row)
        # Approximate linear + quadratic full-attention cost for balanced/dynamic scheduling.
        work = chars + (chars * chars) // 16384
        return work * len(row['answer_keys']) if scale_opts else work

    policy = config['partition']
    if policy == 'dynamic':
        # Group multi-question long-<state> rows together so workers hit shared prefix cache,
        # and keep ultra-long chunks small so dynamic work-stealing eliminates tail stragglers.
        grouped = defaultdict(list)
        singles = []
        for row in rows:
            key = _state_group_digest(row)
            if key is not None:
                grouped[key].append(row)
            else:
                singles.append(row)
        units = []
        for items in grouped.values():
            if len(items) >= 2:
                items.sort(key=lambda r: (_row_char_length(r), r['uid']))
                for start in range(0, len(items), 32):
                    sub = items[start:start + 32]
                    max_c = max(_row_char_length(r) for r in sub)
                    units.append((sum(cost(r) for r in sub), max_c, True, sub))
            else:
                singles.extend(items)
        for row in singles:
            c = _row_char_length(row)
            units.append((cost(row), c, False, [row]))
        units.sort(key=lambda u: (-u[0], u[3][0]['uid']))

        short_limit = max(1, config.get('commit_rows', 256))
        chunks_list = []
        current = []
        current_limit = short_limit
        for _, max_c, is_group, items in units:
            if is_group:
                if current:
                    chunks_list.append([r['uid'] for r in current])
                    current = []
                chunks_list.append([r['uid'] for r in items])
                continue
            target_limit = 4 if max_c >= 40000 else 32 if max_c >= 8000 else short_limit
            if current and (len(current) + len(items) > min(current_limit, target_limit)):
                chunks_list.append([r['uid'] for r in current])
                current = []
                current_limit = target_limit
            if not current:
                current_limit = target_limit
            current.extend(items)
        if current:
            chunks_list.append([r['uid'] for r in current])
        return {
            'policy': 'dynamic',
            'chunks': chunks_list,
            'assignments': [[] for _ in range(ranks)],
            'estimated_character_load': [0] * ranks,
        }

    assignments = [[] for _ in range(ranks)]
    loads = [0] * ranks
    if policy == 'balanced':
        rows = sorted(rows, key=lambda row: (-cost(row), row['uid']))
    for row in rows:
        rank = min(range(ranks), key=lambda index: (loads[index], index)) if policy == 'balanced' else row['index'] % ranks
        assignments[rank].append(row['uid'])
        loads[rank] += cost(row)
    return {'policy': policy, 'assignments': assignments, 'estimated_character_load': loads}


def plan_slot_batches(rows, model, batch_size, batch_tokens, *, max_padding_ratio=1.15):
    """Encode each row once, group shared-prefix long states, and length-bucket the rest."""
    encoded_items = []
    for row in rows:
        tokens, prefix = model.encode_row(row)
        encoded_items.append((row, (tokens, prefix)))

    use_prefix = getattr(model, 'state_prefix_cache', False)
    min_prefix = getattr(model, 'min_prefix_cache_tokens', 1024)
    prefix_groups = defaultdict(list)
    singles = []
    if use_prefix and len(encoded_items) >= 2:
        for item in encoded_items:
            tokens, prefix = item[1]
            if prefix >= min_prefix and len(tokens) > prefix:
                sig = (prefix, hashlib.blake2b(array('i', tokens[:prefix]).tobytes(), digest_size=12).digest())
                prefix_groups[sig].append(item)
            else:
                singles.append(item)
    else:
        singles = encoded_items

    # Yield verified shared-prefix groups first so Hybrid Prefix Cache reuses Block-0 prefill.
    for items in prefix_groups.values():
        if len(items) < 2:
            singles.extend(items)
            continue
        # Guard against any theoretical hash collision by splitting on exact prefix equality.
        buckets = []
        for item in items:
            tokens, prefix = item[1]
            head = tokens[:prefix]
            placed = False
            for bucket in buckets:
                if bucket[0][1][0][:prefix] == head:
                    bucket.append(item)
                    placed = True
                    break
            if not placed:
                buckets.append([item])
        for bucket in buckets:
            if len(bucket) < 2:
                singles.extend(bucket)
                continue
            bucket.sort(key=lambda item: (-len(item[1][0]), item[0]['uid']))
            for start in range(0, len(bucket), batch_size):
                sub = bucket[start:start + batch_size]
                yield [r for r, _ in sub], [e for _, e in sub], len(sub) >= 2

    # Sort remaining rows descending by exact token length for minimal padding waste.
    singles.sort(key=lambda item: (-len(item[1][0]), item[0]['uid']))
    cur_rows, cur_enc, cur_max = [], [], 0
    for row, enc in singles:
        length = len(enc[0])
        if cur_rows and (
            len(cur_rows) >= batch_size
            or (len(cur_rows) + 1) * cur_max > batch_tokens
            or (max_padding_ratio > 1.0 and cur_max / max(length, 1) > max_padding_ratio)
        ):
            yield cur_rows, cur_enc, False
            cur_rows, cur_enc, cur_max = [], [], 0
        if not cur_rows:
            cur_max = length
        cur_rows.append(row)
        cur_enc.append(enc)
        if len(cur_rows) >= batch_size or cur_max > batch_tokens:
            yield cur_rows, cur_enc, False
            cur_rows, cur_enc, cur_max = [], [], 0
    if cur_rows:
        yield cur_rows, cur_enc, False


def prediction_fields(row):
    result = {key: row[key] for key in ("uid", "index", "id", "dataset", "source_id", "task_id", "group",
                                       'kind', 'target', 'supervision', 'answer_keys', 'input_key')}
    result["threshold"] = row["compiled"].get("threshold", 0.5)
    result['reuse_key'] = prediction_key(row)
    for field in ("source_protocol", "score_values", "group_id"):
        if field in row:
            result[field] = row[field]
    if "labels" in row:
        result["labels"] = row["labels"]
    return result


def chunks(folder, expected_identity, *, validate_rows=True):
    seen = set()
    previous = None
    for sequence, (name, value) in enumerate(commit_values(folder)):
        if Path(name).stem != f"{sequence:08d}" or value["sequence"] != sequence:
            raise ValueError("Prediction commit sequence is incomplete")
        if 'run_id' in value and value['run_id'] != expected_identity:
            raise ValueError('预测提交属于其他作业')
        if not value["records"]:
            raise ValueError("Empty prediction commit")
        for row in value["records"]:
            if row["uid"] in seen:
                raise ValueError("Repeated committed prediction")
            seen.add(row["uid"])
            if validate_rows:
                validate_prediction(row)
        yield value


def checked_config(output):
    value = read_json(output / "identity.json")
    config = read_json(output / "config.json")
    if value["config"] != config:
        raise ValueError("Evaluation configuration or source changed after admission")
    return config, value['run_id']


def resolved_config_paths(value):
    if isinstance(value, dict):
        return {key: resolved_config_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolved_config_paths(item) for item in value]
    return str(Path(value).resolve()) if isinstance(value, str) and value.startswith('/') else value


def comparable_config(config):
    resolved = resolved_config_paths(config)
    for model in resolved['models']:
        if 'candidate_transport' in model:
            model['candidate_transport'] = saved_candidate_transport(model)
    return resolved


def configs_compatible_for_resume(saved_config, requested_config):
    left = comparable_config(saved_config)
    right = comparable_config(requested_config)
    if left == right:
        return True
    # Allow resuming legacy admitted slot-checkpoint jobs that predate auto-defaulted batching.
    if len(left.get('models', ())) == len(right.get('models', ())):
        adjusted = {**right, 'models': [dict(item) for item in right['models']]}
        for saved_model, req_model in zip(left['models'], adjusted['models'], strict=True):
            if saved_model.get('kind') == 'checkpoint' and req_model.get('kind') == 'checkpoint':
                for key in ('batch_size', 'batch_tokens'):
                    if key not in saved_model and key in req_model:
                        req_model.pop(key, None)
        if left == adjusted:
            return True
    return False


def _claim_dynamic_chunk(queue_dir, chunk_index, rank):
    claim_path = queue_dir / f'chunk-{chunk_index:06d}.claim'
    try:
        fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, json.dumps({'rank': rank, 'pid': os.getpid()}).encode('utf-8'))
    finally:
        os.close(fd)
    return True


def _clear_dynamic_claims(output, config):
    for model in config.get('models', ()):
        queue_dir = output / model['id'] / 'queue'
        if queue_dir.is_dir():
            for claim in queue_dir.glob('chunk-*.claim'):
                try:
                    claim.unlink()
                except FileNotFoundError:
                    pass


def worker_folder(output, model_id, rank, part=None):
    folder = output / model_id / f'worker-{rank:03d}'
    return folder if part is None else folder / f'part-{part:03d}'


def worker_chunks(folder, run_id, *, validate_rows=True):
    yield from chunks(folder, run_id, validate_rows=validate_rows)
    definition = folder / 'partition.json'
    if definition.is_file():
        for part in range(read_json(definition)['parts']):
            yield from chunks(folder / f'part-{part:03d}', run_id, validate_rows=validate_rows)


def worker(output, model_id, rank, device=None, part=None, parts=None, reference_rows=None, *, reuse_only=False):
    config, expected_identity = checked_config(output)
    reference_rows = config['batch_reference_rows'] if reference_rows is None else reference_rows
    if type(reference_rows) is not int or reference_rows < 0:
        raise ValueError('逐题参照检查数量必须为非负整数')
    if device is not None:
        config['devices'][rank] = device
    model_spec = next(model for model in config["models"] if model["id"] == model_id)
    admitted = read_json(output / 'identity.json')
    layout = admitted['layout']
    dynamic_mode = layout.get('policy') == 'dynamic'
    if dynamic_mode and part is not None:
        raise ValueError('动态队列模式不需要静态子分片')
    order = [] if dynamic_mode else layout['assignments'][rank]
    base_dir = worker_folder(output, model_id, rank)
    if part is None and (base_dir / 'partition.json').is_file():
        raise ValueError('已拆分的 worker 要求指定并行子分片')
    if part is not None:
        if parts != read_json(base_dir / 'partition.json')['parts'] or not 0 <= part < parts:
            raise ValueError('并行子分片与已保存分配不一致')
        order = order[part::parts]
    assigned = set(order)
    worker_dir = worker_folder(output, model_id, rank, part)
    worker_dir.mkdir(parents=True, exist_ok=True)
    with (worker_dir / ".lock").open("a") as lock, ThreadPoolExecutor(max_workers=1) as writer:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress_path = worker_dir / 'progress.json'
        saved_progress = read_json(progress_path) if progress_path.is_file() else (
            read_json(base_dir / 'progress.json') if part is not None and (base_dir / 'progress.json').is_file() else {})
        reuse_complete = saved_progress.get('reuse_complete', saved_progress.get('state') in ('loading_model', 'complete'))
        cached = {}
        if part is not None:
            for chunk in chunks(base_dir, expected_identity):
                cached.update((row['uid'], row) for row in chunk['records'] if row['uid'] in assigned)
        sequence = 0
        for chunk in chunks(worker_dir, expected_identity):
            cached.update((record["uid"], record) for record in chunk["records"])
            sequence += 1
        # In dynamic mode, also know which UIDs other ranks already committed on prior runs.
        global_committed = set(cached)
        if dynamic_mode:
            for other_rank in range(len(config['devices'])):
                if other_rank == rank:
                    continue
                other_dir = worker_folder(output, model_id, other_rank)
                if other_dir.is_dir():
                    for chunk in worker_chunks(other_dir, expected_identity, validate_rows=False):
                        global_committed.update(record['uid'] for record in chunk['records'])
        restored = len(cached)
        committed = restored
        fresh = 0
        model = None
        torch_mod = None
        records = []
        pending_commit = None
        pending = []
        pending_lengths = []
        reference_counts = {}
        reference_checks = []
        env_batch_size = os.environ.get("JEV_EVAL_BATCH_SIZE")
        env_batch_tokens = os.environ.get("JEV_EVAL_BATCH_TOKENS")
        batch_size = (
            int(env_batch_size)
            if (env_batch_size and not config["timing"]["enabled"])
            else model_spec.get("batch_size", 1)
        )
        batch_tokens = (
            int(env_batch_tokens)
            if (env_batch_tokens and not config["timing"]["enabled"])
            else model_spec.get("batch_tokens", 32768)
        )
        batch_kinds = model_spec.get("batch_kinds")

        def can_batch(row):
            return batch_size > 1 and (batch_kinds is None or row["kind"] in batch_kinds)
        visited = set(cached) if dynamic_mode else set()
        began = time.monotonic()
        last_progress_write = 0.0
        def progress_snapshot(state, saved):
            return {"state": state, "pid": os.getpid(),
                "model": model_id, "rank": rank, "device": config["devices"][rank],
                **({'part': part, 'parts': parts} if part is not None else {}),
                "committed": saved, "restored": restored, "new_predictions": fresh,
                'reuse_complete': reuse_complete,
                "batch_size": batch_size,
                "batch_reference_rows": reference_rows,
                "reuse_only": reuse_only,
                "weight_readback": getattr(model, 'weight_readback', None),
                "optimization": getattr(model, 'optimization', None),
                "elapsed_seconds": time.monotonic() - began}
        def progress(state, *, force=False):
            nonlocal last_progress_write
            now = time.monotonic()
            if state == 'running' and not force and (now - last_progress_write) < 15.0:
                return
            write_json(progress_path, progress_snapshot(state, committed), fsync=False)
            last_progress_write = now
        def persist(chunk, snapshot):
            started = time.monotonic()
            write_json(worker_dir / f"{chunk['sequence']:08d}.json", chunk, compact=True, fsync=True)
            snapshot['last_commit_seconds'] = time.monotonic() - started
            snapshot['elapsed_seconds'] = time.monotonic() - began
            write_json(progress_path, snapshot, fsync=False)
            return snapshot['committed']
        def collect_commit(*, wait=False):
            nonlocal committed, pending_commit
            if pending_commit is not None and (wait or pending_commit.done()):
                committed = pending_commit.result()
                pending_commit = None
        def commit(*, overlap=False):
            nonlocal sequence, committed, records, pending_commit, last_progress_write
            collect_commit(wait=True)
            if not records:
                return
            chunk = {'sequence': sequence, 'run_id': expected_identity, 'records': records}
            snapshot = progress_snapshot('running', committed + len(records))
            if overlap:
                pending_commit = writer.submit(persist, chunk, snapshot)
            else:
                committed = persist(chunk, snapshot)
            last_progress_write = time.monotonic()
            sequence += 1
            records = []
        def ensure_model_loaded():
            nonlocal model, torch_mod
            if model is not None:
                return
            import torch
            from .unified_models import load_model
            torch_mod = torch
            torch.set_num_threads(1)
            torch.cuda.set_device(config["devices"][rank])
            runtime = {"python": sys.version, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(config["devices"][rank]),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
            runtime_path = worker_dir / 'runtime.json'
            previous = read_json(runtime_path) if runtime_path.is_file() else runtime
            if previous != runtime:
                if device is None or config['timing']['enabled']:
                    for key in ('python', 'torch', 'device'):
                        if previous.get(key) != runtime[key]:
                            raise ValueError(f"Worker {key} changed from {previous.get(key)!r} to {runtime[key]!r}")
                history_path = worker_dir / 'runtime-history.json'
                history = read_json(history_path) if history_path.is_file() else [previous]
                history.append(runtime)
                write_json(history_path, history)
            write_json(worker_dir / "runtime.json", runtime)
            progress("loading_model", force=True)
            model = load_model(model_spec, config["devices"][rank])
            progress('running', force=True)
            if config['timing']['enabled']:
                progress('warming_up', force=True)
                sources = {}
                for item in all_rows:
                    sources.setdefault(item['source_id'], []).append(item)
                probes = []
                selected = []
                groups = list(sources.values())
                if batch_size > 1 and model.candidate_batching:
                    # 各卡共同覆盖全部来源，每张设备都使用真实题目预热批量前向。
                    groups = groups[rank::len(config["devices"])] or [groups[rank % len(groups)]]
                for items in groups:
                    ordered = sorted(items, key=lambda item: (-_row_char_length(item), item['uid']))
                    selected.extend(ordered[:config['timing']['warmup_per_source']])
                for start in range(0, len(selected), batch_size):
                    window = selected[start:start + batch_size]
                    batchable = [item for item in window if can_batch(item)]
                    scored = iter(model.score_batch(batchable) if batchable else ())
                    for item in window:
                        values, audit = next(scored) if can_batch(item) else model.score(item)
                        validate_prediction({**prediction_fields(item), 'probabilities': values, 'audit': audit})
                        probes.append({'uid': item['uid'], 'source_id': item['source_id']})
                torch.cuda.synchronize(config['devices'][rank])
                write_json(worker_dir / 'warmup.json', {'status': 'passed', 'probes': probes})
            progress("running", force=True)
        def record_batch_outputs(batch_rows, scored, seconds=None):
            nonlocal fresh
            timed = seconds is not None
            if len(scored) != len(batch_rows):
                raise ValueError("Native batch returned an incorrect prediction count")
            selected = []
            for index, item in enumerate(batch_rows):
                kind = item["kind"]
                if reference_counts.get(kind, 0) < reference_rows:
                    selected.append(index)
                    reference_counts[kind] = reference_counts.get(kind, 0) + 1
            if selected:
                reference_checks.extend(compare_batch_predictions([batch_rows[index] for index in selected],
                    [scored[index] for index in selected], [model.score(batch_rows[index]) for index in selected]))
                write_json(worker_dir / "batch-reference.json", {"status": "passed", "checks": reference_checks})
            peak_bytes = torch_mod.cuda.max_memory_allocated(config["devices"][rank]) if torch_mod is not None and torch_mod.cuda.is_available() else 0
            for item, (values, audit) in zip(batch_rows, scored):
                audit = {**audit, "device_peak_allocated_bytes": peak_bytes}
                if timed:
                    audit = {**audit, "inference_seconds": seconds / len(batch_rows),
                             "batch_wall_seconds": seconds, "timing_protocol": "synchronized_batch_seconds_per_question"}
                record = {**prediction_fields(item), "probabilities": values, "audit": audit}
                validate_prediction(record)
                records.append(record)
                fresh += 1
                if len(records) >= config["commit_rows"]:
                    commit(overlap=True)
            collect_commit()
            if pending_commit is None:
                progress('running')
        def flush_batch():
            if not pending:
                return
            timed = config["timing"]["enabled"]
            seconds = None
            if timed:
                torch_mod.cuda.synchronize(config["devices"][rank])
                started = time.perf_counter()
            scored = model.score_batch(pending)
            if timed:
                torch_mod.cuda.synchronize(config["devices"][rank])
                seconds = time.perf_counter() - started
            batch_rows = list(pending)
            pending.clear()
            pending_lengths.clear()
            record_batch_outputs(batch_rows, scored, seconds=seconds)
        def score_single_row(row):
            nonlocal fresh
            fields = prediction_fields(row)
            if config['timing']['enabled']:
                torch_mod.cuda.synchronize(config["devices"][rank])
                started = time.perf_counter()
            values, audit = model.score(row)
            if config['timing']['enabled']:
                torch_mod.cuda.synchronize(config["devices"][rank])
                audit = {**audit, 'inference_seconds': time.perf_counter() - started,
                         'timing_protocol': 'synchronized_encoding_forward_probability_batch1', 'batch_size': 1}
            record = {**fields, "probabilities": values, "audit": audit}
            validate_prediction(record)
            records.append(record)
            fresh += 1
            if len(records) >= config["commit_rows"]:
                commit(overlap=True)
            collect_commit()
            if pending_commit is None:
                progress('running')
        def process_uids(uids):
            uncached_rows = []
            for uid in uids:
                collect_commit()
                row = indexed[uid]
                visited.add(uid)
                if uid in cached:
                    fields = prediction_fields(row)
                    old = cached[uid]
                    if any(old[key] != value for key, value in fields.items()):
                        raise ValueError("Saved prediction differs from the complete original input")
                    continue
                if dynamic_mode and uid in global_committed:
                    continue
                uncached_rows.append(row)
            if not uncached_rows:
                return
            ensure_model_loaded()
            # Fast length-bucketed + shared-prefix-cached path for slot-LM checkpoints (shield_jev/v3/v4).
            if (batch_size > 1 and not model.candidate_batching and not config["timing"]["enabled"]
                    and hasattr(model, "encode_row")):
                batchable_rows = [row for row in uncached_rows if can_batch(row)]
                non_batchable_rows = [row for row in uncached_rows if not can_batch(row)]
                window_size = 4096
                for start in range(0, len(batchable_rows), window_size):
                    window = batchable_rows[start:start + window_size]
                    for batch_rows, batch_enc, use_prefix in plan_slot_batches(
                            window, model, batch_size, batch_tokens):
                        scored = model.score_batch(batch_rows, preencoded=batch_enc, use_prefix_cache=use_prefix)
                        record_batch_outputs(batch_rows, scored)
                for row in non_batchable_rows:
                    score_single_row(row)
                return
            for row in uncached_rows:
                collect_commit()
                if can_batch(row):
                    if model.candidate_batching:
                        if (pending and config["timing"]["enabled"]
                                and (pending[-1]["dataset"], pending[-1]["source_id"]) != (row["dataset"], row["source_id"])):
                            flush_batch()
                        pending.append(row)
                        if len(pending) == batch_size:
                            flush_batch()
                        continue
                    length = model.input_tokens(row)
                    if pending and (len(pending) == batch_size or
                            (len(pending) + 1) * max(max(pending_lengths), length) > batch_tokens):
                        flush_batch()
                    pending.append(row)
                    pending_lengths.append(length)
                    if len(pending) == batch_size or length > batch_tokens:
                        flush_batch()
                    continue
                if pending:
                    flush_batch()
                score_single_row(row)
            flush_batch()

        progress("loading_inputs", force=True)
        # Skip normalizing rows belonging to other ranks in static non-timed runs (~75% startup & RAM saved on 4 GPUs).
        need_all_rows = dynamic_mode or config['timing']['enabled']
        all_rows = list(iter_inputs(config, uid_filter=None if need_all_rows else assigned))
        indexed = {row['uid']: row for row in all_rows}
        reuse_uids = (
            [uid for chunk_uids in layout['chunks'] for uid in chunk_uids if uid not in global_committed]
            if dynamic_mode and rank == 0 else
            ([] if dynamic_mode else [uid for uid in assigned if uid not in cached])
        )
        matches = {}
        for uid in reuse_uids:
            matches.setdefault(prediction_key(indexed[uid]), []).append(uid)
        native_inputs = (native_input_index(indexed[uid] for uid in reuse_uids)
                         if reuse_uids and any(item.get('native') for item in admitted.get('reuse', [])) else None)
        for key, old, receipt in reusable_predictions(admitted, model_id, {} if reuse_complete else matches, native_inputs=native_inputs):
            for uid in matches[key]:
                if reuse_only and any(indexed[uid][field] != old[field] for field in ('id', 'source_id')):
                    continue
                if uid in cached or uid in global_committed:
                    continue
                record = {**old, **prediction_fields(indexed[uid]), 'audit': {**old['audit'], 'reused_from': receipt}}
                validate_prediction(record)
                cached[uid] = record
                global_committed.add(uid)
                visited.add(uid)
                records.append(record)
                restored += 1
                if len(records) >= config['commit_rows']:
                    commit()
        reuse_complete = True
        commit()
        if reuse_only:
            expected_uids = set(indexed) if dynamic_mode else assigned
            if dynamic_mode and rank != 0:
                progress("complete", force=True)
                return
            if (missing := expected_uids - global_committed):
                raise ValueError(f'仅复用预测的作业缺少 {len(missing)} 道原题的预测')

        if dynamic_mode:
            queue_dir = output / model_id / 'queue'
            queue_dir.mkdir(parents=True, exist_ok=True)
            reuse_flag = queue_dir / 'reuse-done.json'
            if admitted.get('reuse'):
                if rank == 0:
                    write_json(reuse_flag, {'run_id': expected_identity, 'restored': restored}, fsync=False)
                else:
                    while not reuse_flag.is_file():
                        time.sleep(0.2)
                    other_dir = worker_folder(output, model_id, 0)
                    if other_dir.is_dir():
                        for chunk in worker_chunks(other_dir, expected_identity, validate_rows=False):
                            global_committed.update(record['uid'] for record in chunk['records'])
            for chunk_idx, chunk_uids in enumerate(layout['chunks']):
                remaining = [uid for uid in chunk_uids if uid not in global_committed]
                if not remaining:
                    continue
                if not _claim_dynamic_chunk(queue_dir, chunk_idx, rank):
                    continue
                process_uids(remaining)
                global_committed.update(remaining)
            flush_batch()
            commit()
            if committed != restored + fresh:
                raise ValueError("Worker dynamic prediction commit count mismatch")
        else:
            if batch_size > 1 and config["timing"]["enabled"]:
                order = sorted(order, key=lambda uid: (indexed[uid]["dataset"], indexed[uid]["source_id"]))
            process_uids(order)
            flush_batch()
            commit()
            if set(cached) - visited or visited != assigned:
                raise ValueError("Saved predictions lie outside this configured shard")
            if committed != len(visited):
                raise ValueError("Worker prediction coverage differs from its original input shard")
        progress("complete", force=True)


def summarize(output, allow_partial=False):
    config, expected_identity = checked_config(output)
    admitted = read_json(output / "identity.json")
    expected = {row["uid"]: prediction_fields(row) for row in iter_inputs(config)}
    dynamic_mode = admitted['layout'].get('policy') == 'dynamic'
    positions = {} if dynamic_mode else {uid: rank for rank, uids in enumerate(admitted['layout']['assignments']) for uid in uids}
    result = {'protocol': PROTOCOL, 'run_id': expected_identity,
              "expected_rows_per_model": len(expected), "models": {}, "status": "complete",
              "excluded_overlength_rows": admitted['scope'].get('excluded_overlength_rows', 0),
              "excluded_overlength": admitted['scope'].get('excluded_overlength', [])}
    for model in config["models"]:
        predictions = {}
        for rank in range(len(config["devices"])):
            for chunk in worker_chunks(output / model["id"] / f"worker-{rank:03d}", expected_identity):
                for row in chunk["records"]:
                    if row["uid"] in predictions or row["uid"] not in expected or (not dynamic_mode and positions[row['uid']] != rank):
                        raise ValueError("Repeated, unknown or misplaced prediction")
                    fields = expected[row["uid"]]
                    if 'group_id' in fields:
                        row.setdefault('group_id', fields['group_id'])
                    if any(row[key] != value for key, value in fields.items()):
                        raise ValueError("Prediction metadata differs from original inputs")
                    predictions[row["uid"]] = row
        complete = len(predictions) == len(expected)
        if not complete and not allow_partial:
            raise ValueError("Incomplete predictions for " + model["id"])
        metrics = GroupedMetrics()
        folder = output / model["id"]
        folder.mkdir(exist_ok=True)
        temporary = folder / f'predictions.jsonl.{uuid4().hex}.pending'
        with temporary.open("w") as stream:
            for row in sorted(predictions.values(), key=lambda item: item["index"]):
                metrics.add(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(folder / "predictions.jsonl")
        model_result = {"status": "complete" if complete else "partial", "rows": len(predictions),
                        "expected_rows": len(expected), "coverage": len(predictions) / len(expected),
                        "inference_errors": 0, "truncated_inputs": 0, "metrics": metrics.result(),
                        'predictions_file': 'predictions.jsonl'}
        write_json(folder / "summary.json", model_result)
        result["models"][model["id"]] = model_result
        if not complete:
            result["status"] = "partial"
    write_json(output / "summary.json", result)
    from .unified_report import write_report
    write_report(output, result)
    return result


def runtime_environment(config, spec, output):
    runtime = config["runtimes"].get(spec.get("runtime"), {})
    environment = os.environ.copy()
    for key in ("JEV_EVAL_PREFIX_CACHE", "JEV_EVAL_REQUIRE_FAST_KERNELS", "JEV_EVAL_MAX_INPUT_TOKENS", "JEV_DEVICE_MAP"):
        environment.pop(key, None)
    environment.update(runtime.get("env", {}))
    # 每个模型使用自己的依赖目录，正式工程始终排在最前面。
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + runtime.get("pythonpath", []))
    default_cache = Path(os.environ.get("SHIELD_JEV_CACHE_ROOT", "/var/cache/shield-jev")) / "evaluation" / spec["id"]
    temporary = Path(runtime["cache_dir"]) if "cache_dir" in runtime else default_cache
    for name in ("temporary", "triton", "inductor", "extensions", "cuda"):
        (temporary / name).mkdir(parents=True, exist_ok=True)
    environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_DEACTIVATE_ASYNC_LOAD="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TMPDIR=str(temporary / "temporary"),
        TRITON_CACHE_DIR=str(temporary / "triton"), TORCHINDUCTOR_CACHE_DIR=str(temporary / "inductor"),
        TORCH_EXTENSIONS_DIR=str(temporary / "extensions"), CUDA_CACHE_PATH=str(temporary / "cuda"))
    return runtime.get("python", sys.executable), environment


def worker_devices(model, device):
    if 'model_device_groups' in model:
        placement = next((group for group in model['model_device_groups'] if group[0] == device), None)
        if placement is None:
            raise ValueError(f"模型 {model['id']} 的设备组缺少主设备 {device}")
        return set(placement)
    return {device, *model.get('model_devices', ())}


def start_worker(output, model, worker_rank, part, device, parts, reference_rows, reuse_only, runtime):
    executable, environment = runtime
    folder = worker_folder(output, model, worker_rank, part)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'stdout.log').open('a') as stdout, (folder / 'stderr.log').open('a') as stderr:
        return subprocess.Popen([executable, '-u', '-m', 'evaluators.benchmark', '_worker',
            '--output', str(output), '--model', model, '--rank', str(worker_rank),
            *(['--device', device] if device is not None else []),
            *(['--part', str(part), '--parts', str(parts)] if part is not None else []),
            *(['--batch-reference-rows', str(reference_rows)] if reference_rows is not None else []),
            *(['--reuse-only'] if reuse_only else [])],
            cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)


def write_partition_progress(output, model, rank, parts, progress, began):
    complete = len(progress) == parts and all(item['state'] == 'complete' for item in progress)
    write_json(worker_folder(output, model, rank) / 'progress.json', {
        'state': 'complete' if complete else 'running', 'pid': os.getpid(),
        'model': model, 'rank': rank, 'parts': parts, 'workers': progress,
        'reuse_complete': all(item.get('reuse_complete', False) for item in progress),
        **{key: sum(item[key] for item in progress) for key in ('committed', 'restored', 'new_predictions')},
        'elapsed_seconds': time.monotonic() - began})


def schedule_workers(output, config, active, began, devices, rank, parts, reference_rows, reuse_only):
    models = {model['id']: model for model in config['models']}
    launches = ([(rank, part) for part in range(parts)] if rank is not None else
                [(index, None) for index in range(len(config['devices']))])
    pending = [deque(models) for _ in launches]
    runtimes = {}
    progress = {model: {} for model in models}
    pids = {model: {} for model in models}
    completed = Counter()
    failures = {}
    worker_receipt = 'workers.json' if rank is None else f'workers-rank-{rank:03d}.json'
    last_status_write = 0.0
    while active or any(pending):
        changed = False
        for slot, (model, child, _) in list(active.items()):
            code = child.poll()
            if code not in (None, 0):
                folder = worker_folder(output, model, *launches[slot])
                error = f'评测进程退出，退出码 {code}，日志位于 {folder / "stderr.log"}'
                if len(models) == 1:
                    raise RuntimeError(error)
                failures.setdefault(model, error)
            path = worker_folder(output, model, *launches[slot]) / 'progress.json'
            if path.is_file():
                progress[model][slot] = read_json(path)
            if code == 0:
                completed[model] += 1
            if code is not None:
                del active[slot]
                changed = True

        occupied = set().union(*(group for _, _, group in active.values()))
        for slot, (worker_rank, part) in enumerate(launches):
            while pending[slot] and pending[slot][0] in failures:
                pending[slot].popleft()
            if slot in active or not pending[slot]:
                continue
            model = pending[slot][0]
            device = devices[slot] if devices is not None else None
            group = worker_devices(models[model], device or config['devices'][worker_rank])
            if occupied & group:
                continue
            if model not in runtimes:
                runtimes[model] = runtime_environment(config, models[model], output)
            child = start_worker(output, model, worker_rank, part, device, parts, reference_rows, reuse_only,
                                 runtimes[model])
            active[slot] = model, child, group
            pids[model][slot] = child.pid
            occupied.update(group)
            pending[slot].popleft()
            changed = True

        current = next((model for model in models if model not in failures and completed[model] < len(launches)),
                       next(reversed(models)))
        reports = {model: {'state': ('failed' if model in failures else
                                     'complete' if completed[model] == len(launches) else
                                     'running' if pids[model] else 'queued'),
                           **({'error': failures[model]} if model in failures else {}),
                           'workers': [items[slot] for slot in sorted(items)]}
                   for model, items in progress.items()}
        workers = reports[current]['workers']
        if rank is not None:
            write_partition_progress(output, current, rank, parts, workers, began)
            workers = [read_json(path) for worker_rank in range(len(config['devices']))
                       for path in [worker_folder(output, current, worker_rank) / 'progress.json']
                       if path.is_file()]
        if changed:
            receipt = {'model': current, 'pids': [pids[current][slot] for slot in sorted(pids[current])]}
            if len(models) > 1:
                receipt['active'] = [{'model': model, 'rank': launches[slot][0], 'pid': child.pid,
                                      'devices': sorted(group)} for slot, (model, child, group) in active.items()]
            write_json(output / worker_receipt, receipt)
        status = {'state': 'failed' if any(item['state'] == 'failed' for item in workers) else 'running',
                  'pid': os.getpid(), 'model': current, 'workers': workers,
                  'elapsed_seconds': time.monotonic() - began}
        if len(models) > 1:
            status['model_progress'] = reports
        now = time.monotonic()
        if changed or (now - last_status_write) >= 5.0:
            write_status(output, status)
            last_status_write = now
        if active:
            time.sleep(1)
    return failures


def controller(output, lock_fd, devices=None, rank=None, parts=None, reference_rows=None, *, reuse_only=False):
    config, _ = checked_config(output)
    active = {}
    failures = {}
    began = time.monotonic()
    def interrupted(signum, frame):
        raise InterruptedError("Evaluation controller received signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        if rank is None and read_json(output / 'identity.json')['layout'].get('policy') == 'dynamic':
            _clear_dynamic_claims(output, config)
        failures = schedule_workers(output, config, active, began, devices, rank, parts, reference_rows, reuse_only)
        if rank is not None:
            model = config['models'][0]
            with (output / '.lock').open('a') as summary_lock:
                fcntl.flock(summary_lock, fcntl.LOCK_EX)
                if any(not (path := worker_folder(output, model['id'], index) / 'progress.json').is_file()
                       or read_json(path)['state'] != 'complete'
                       for model in config['models'] for index in range(len(config['devices']))):
                    return
                result = summarize(output)
        else:
            result = summarize(output, allow_partial=bool(failures))
        if failures:
            raise RuntimeError('评测失败的模型：' + '、'.join(failures))
        write_status(output, {"state": "complete", "pid": os.getpid(),
                    "models": list(result["models"]), "elapsed_seconds": time.monotonic() - began})
    except BaseException as error:
        if rank is not None:
            path = worker_folder(output, config['models'][0]['id'], rank) / 'progress.json'
            previous = read_json(path) if path.is_file() else {}
            write_json(path, {**previous, 'state': 'failed', 'pid': os.getpid(), 'error': str(error)})
        write_status(output, {"state": "interrupted" if isinstance(error, (InterruptedError, KeyboardInterrupt)) else "failed",
                   "pid": os.getpid(), "error": type(error).__name__ + ": " + str(error),
                   **({'model_errors': failures} if failures else {})})
        raise
    finally:
        for _, child, _ in active.values():
            if child.poll() is None:
                child.terminate()
        for _, child, _ in active.values():
            if child.poll() is None:
                child.wait(timeout=60)
        os.close(lock_fd)


def compare_batch_predictions(rows, actual, expected):
    checks = []
    for row, (values, audit), (reference, reference_audit) in zip(rows, actual, expected, strict=True):
        for probabilities, details in ((values, audit), (reference, reference_audit)):
            validate_prediction({**prediction_fields(row), "probabilities": probabilities, "audit": details})
        difference = max(abs(a - b) for a, b in zip(values, reference, strict=True))
        def decision(probabilities):
            if row["kind"] == "multi-choice":
                return [index for index, value in enumerate(probabilities) if value >= row["compiled"].get("threshold", 0.5)]
            return max(range(len(probabilities)), key=probabilities.__getitem__)
        if difference > 0.05 or decision(values) != decision(reference):
            raise ValueError("真实原题的批量概率或判定与逐题参照不符：" + str({
                "uid": row["uid"], "probabilities": values, "reference": reference}))
        checks.append({'uid': row['uid'], 'id': row['id'], 'dataset': row['dataset'],
                       'input_key': row['input_key'], 'kind': row['kind'],
                       "max_probability_difference": difference,
                       "audit": {key: audit.get(key) for key in ("batch_size", "window_forwards", "max_forward_sequences")}})
    return checks


def validate_batch(config, count, dense_attention_reference=False, *, warmup=False):
    import torch
    from .unified_models import load_model

    if count < 2 or len(config["models"]) != 1:
        raise ValueError("批量核验要求单个模型及每种题型至少两道真实原题")
    spec = config["models"][0]
    if spec.get("batch_size", 1) < 2:
        raise ValueError("批量核验要求 batch_size 大于一")
    buckets = {}
    batch_kinds = spec.get("batch_kinds")
    for row in iter_inputs(config):
        if batch_kinds is not None and row["kind"] not in batch_kinds:
            continue
        bucket = buckets.setdefault(row["kind"], [])
        if len(bucket) < count:
            bucket.append(row)
    rows = [row for bucket in buckets.values() for row in bucket]
    if len(rows) < 2:
        raise ValueError("可用于批量核验的真实原题不足两道")
    torch.set_num_threads(1)
    torch.cuda.set_device(config["devices"][0])
    model = load_model(spec, config["devices"][0])
    print(json.dumps({"event": "batch_reference_inputs", "rows": len(rows),
                      "kinds": {kind: len(bucket) for kind, bucket in buckets.items()}}), flush=True)
    if warmup:
        model.score_batch(rows)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    actual = model.score_batch(rows)
    torch.cuda.synchronize()
    batch_seconds = time.perf_counter() - began
    batch_peak_bytes = torch.cuda.max_memory_allocated()
    print(json.dumps({"event": "batch_forward_complete", "seconds": batch_seconds}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    reference = nullcontext()
    if dense_attention_reference:
        from training.runtime.inference_attention import dense_block_attention_reference
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        block_calls = getattr(qwen.ALL_ATTENTION_FUNCTIONS['sdpa'], 'statistics', {}).get('block_calls', 0)
        linear_calls = getattr(qwen.Qwen3_5GatedDeltaNet.forward, 'statistics', {}).get('chunked_calls', 0)
        if block_calls + linear_calls < 1:
            raise ValueError('真实原题未执行分区注意力或线性注意力分段')
        reference = dense_block_attention_reference()
    with reference:
        if warmup:
            [model.score(row) for row in rows]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
        expected = [model.score(row) for row in rows]
    torch.cuda.synchronize()
    reference_seconds = time.perf_counter() - began
    reference_peak_bytes = torch.cuda.max_memory_allocated()
    checks = compare_batch_predictions(rows, actual, expected)
    largest = max(value[1].get("max_forward_sequences", 0) for value in actual)
    if largest < 2:
        raise ValueError("原生前向没有执行真实批量")
    return {"status": "passed", "rows": len(rows), "batch_seconds": batch_seconds,
            "reference_seconds": reference_seconds, "max_forward_sequences": largest, "checks": checks,
            "batch_peak_allocated_bytes": batch_peak_bytes,
            "reference_peak_allocated_bytes": reference_peak_bytes,
            "dense_attention_reference": dense_attention_reference,
            "warmup_forwards_per_path": int(warmup),
            "optimization": getattr(model, 'optimization', None)}


def benchmark_batch(config, admitted, budgets, count, repeats):
    output = experiment_output(Path(config['output_dir']) / 'batch-benchmark.json')
    import torch
    from .unified_models import load_model

    if (len(config["models"]) != 1 or count < 2 or repeats < 2 or
            not budgets or any(value < 1 for value in budgets) or budgets != sorted(set(budgets))):
        raise ValueError("批量测速要求单个模型、递增 token 预算、至少两道原题和两次测量")
    spec = config["models"][0]
    if spec["kind"] not in {"elephant", "d3", "clef", "kev", "onejev", "startlux"}:
        raise ValueError("批量测速要求支持原生候选合批的发布模型")
    if count > spec["batch_size"]:
        raise ValueError("测速题数超过配置的原题批量窗口")
    cached = set()
    indexed = {row["uid"]: row for row in iter_inputs(config)}
    cached.update(key for key, _, _ in reusable_predictions(admitted, spec['id'],
                  {prediction_key(row) for row in indexed.values()},
                  native_inputs=native_input_index(indexed.values()) if any(item.get('native') for item in admitted.get('reuse', [])) else None))
    rows = []
    for uid in admitted["layout"]["assignments"][0]:
        if prediction_key(indexed[uid]) in cached:
            continue
        row = indexed[uid]
        if "batch_kinds" in spec and row["kind"] not in spec["batch_kinds"]:
            continue
        if rows and (row["dataset"], row["source_id"], row["kind"]) != (
                rows[0]["dataset"], rows[0]["source_id"], rows[0]["kind"]):
            break
        rows.append(row)
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError("同一来源和题型的未完成原题不足测速题数")
    output.parent.mkdir(parents=True, exist_ok=True)
    device = config["devices"][0]
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    model = load_model({**spec, "batch_tokens": budgets[0]}, device)
    report = {"status": "running", "identity_sha256": digest(admitted), "device": device,
              "source_id": rows[0]["source_id"], "kind": rows[0]["kind"],
              'rows': [{'uid': row['uid'], 'input_key': row['input_key']} for row in rows],
              "repeats": repeats, "measurements": []}
    write_json(output, report)
    baseline = None
    for budget in budgets:
        model.batch_tokens = budget
        print(json.dumps({"event": "batch_benchmark_warmup", "batch_tokens": budget,
                          "rows": len(rows)}), flush=True)
        model.score_batch(rows)
        torch.cuda.synchronize(device)
        for repeat in range(repeats):
            torch.cuda.reset_peak_memory_stats(device)
            began = time.perf_counter()
            actual = model.score_batch(rows)
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - began
            if baseline is None:
                baseline = actual
            checks = compare_batch_predictions(rows, actual, baseline)
            value = {"batch_tokens": budget, "repeat": repeat, "rows": len(rows),
                     "seconds": seconds, "rows_per_second": len(rows) / seconds,
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                     "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                     "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                     "max_forward_sequences": max(audit["max_forward_sequences"] for _, audit in actual),
                     "window_forwards": actual[0][1]["window_forwards"],
                     "boundary_forwards": actual[0][1]["boundary_forwards"],
                     "max_probability_difference": max(check["max_probability_difference"] for check in checks)}
            report["measurements"].append(value)
            write_json(output, report)
            print(json.dumps({"event": "batch_benchmark_measurement", **value}), flush=True)
    report["status"] = "passed"
    write_json(output, report)
    return report


def launch_config(config, resume=False, foreground=False, devices=None, rank=None, parts=None, reference_rows=None, *, reuse_only=False):
    if reference_rows is not None and (type(reference_rows) is not int or reference_rows < 0):
        raise ValueError('逐题参照检查数量必须为非负整数')
    if rank is not None or parts is not None:
        if (not resume or rank is None or parts is None or parts < 1
                or not 0 <= rank < len(config['devices']) or len(config['models']) != 1 or devices is None):
            raise ValueError('并行恢复要求单个模型、原 worker 编号、正数子分片数量和设备列表')
    if devices is not None:
        if (not resume or len(devices) != (len(config['devices']) if rank is None else parts)
                or len(set(devices)) != len(devices)
                or any(not device.startswith('cuda:') or not device[5:].isdigit() for device in devices)):
            raise ValueError('恢复设备数量需要匹配执行分片数量，并指定互不重复的 cuda:N 设备')
    output = Path(config["output_dir"])
    if resume:
        if os.environ.get('SHIELD_JEV_EXPERIMENT_DIR') or not output.is_dir():
            output = experiment_output(output)
            config = {**config, 'output_dir': str(output)}
        if not (output / "identity.json").is_file():
            raise ValueError("Resume requires an existing admitted evaluation")
    else:
        output = experiment_output(output)
        config = {**config, 'output_dir': str(output),
                  'fingerprint_cache': str(experiment_output(config.get('fingerprint_cache', output.parent / '.evaluation-fingerprints')))}
        output.mkdir(parents=True, exist_ok=False)
    lock_path = (output / '.lock' if rank is None else
                 worker_folder(output, config['models'][0]['id'], rank) / '.lock')
    lock = lock_path.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if resume:
        current = read_json(output / 'identity.json')
        if not configs_compatible_for_resume(current['config'], config):
            raise ValueError('恢复配置与已有作业不同')
    else:
        current = identity(config)
        write_json(output / "config.json", config)
        write_json(output / "identity.json", current)
    if rank is not None:
        folder = worker_folder(output, config['models'][0]['id'], rank)
        definition = {'parts': parts, 'run_id': current['run_id']}
        path = folder / 'partition.json'
        if path.is_file() and read_json(path) != definition:
            raise ValueError('并行恢复的子分片数量或作业发生变化')
        write_json(path, definition)
    write_status(output, {"state": "starting", "expected_rows": current["scope"]["rows"]})
    if foreground:
        controller(output, os.dup(lock.fileno()), devices, rank, parts, reference_rows, reuse_only=reuse_only)
    else:
        label = 'controller' if rank is None else f'controller-rank-{rank:03d}'
        with (output / f'{label}.stdout.log').open('a') as stdout, (output / f'{label}.stderr.log').open('a') as stderr:
            child = subprocess.Popen([sys.executable, "-u", "-m", "evaluators.benchmark", "_controller",
                "--output", str(output), "--lock-fd", str(lock.fileno()),
                *(['--devices', *devices] if devices is not None else []),
                *(['--rank', str(rank), '--parts', str(parts)] if rank is not None else []),
                *(['--batch-reference-rows', str(reference_rows)] if reference_rows is not None else []),
                *(['--reuse-only'] if reuse_only else [])], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                start_new_session=True, pass_fds=(lock.fileno(),))
        receipt = 'job.json' if rank is None else f'job-rank-{rank:03d}.json'
        write_json(output / receipt, {'pid': child.pid, 'output_dir': str(output), 'run_id': current['run_id']})
        print(json.dumps({"state": "started", "pid": child.pid, "output_dir": str(output)}), flush=True)
    lock.close()


def main():
    parser = argparse.ArgumentParser(description="Configured evaluation for published decision models and trained checkpoints")
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "resume", "validate", "summarize", "status"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--model", help="仅使用配置中指定的模型，并使用独立输出目录")
        selection = command.add_mutually_exclusive_group()
        selection.add_argument('--group', nargs='+', help='从正式目录选择评测分组；ALL_GRC 包含金融和法律来源')
        selection.add_argument('--all', action='store_true', help='选择正式目录当前集合中的全部评测输入')
        command.add_argument("--exclude-easy-benchmarks", action=argparse.BooleanOptionalAction, default=None,
                             help="Skip the designated GRC sources and subtasks before inference")
        if name in ("run", "resume"):
            command.add_argument("--foreground", action="store_true")
            command.add_argument('--reuse-only', action='store_true', help='仅合并已有预测，存在缺失时立即报错')
            command.add_argument('--local-models', action='store_true', help='使用已准备的实例本地权重')
        if name == 'resume':
            command.add_argument('--devices', nargs='+', help='恢复时使用的 cuda:N 设备')
            command.add_argument('--rank', type=int, help='仅恢复指定的原 worker')
            command.add_argument('--parts', type=int, help='将指定 worker 拆分为独立并行子分片')
            command.add_argument('--batch-reference-rows', type=int, help='恢复时每种题型的逐题参照检查数量，0 表示关闭')
        if name == "summarize":
            command.add_argument("--allow-partial", action="store_true")
        if name == "validate":
            command.add_argument('--inputs-only', action='store_true', help='完整校验输入与范围，不加载模型')
            command.add_argument('--reuse-coverage', action='store_true', help='统计可复用预测和实际缺题，不加载模型')
            command.add_argument("--batch-reference", type=int, help="每种题型使用指定数量的真实原题核验批量推理")
            command.add_argument('--dense-attention-reference', action='store_true',
                                 help='批量核验时使用原生完整分区掩码计算逐题参照')
            command.add_argument("--batch-benchmark", nargs="+", type=int, help="使用相同未完成原题测量各填充 token 预算")
            command.add_argument("--batch-benchmark-rows", type=int, default=16)
            command.add_argument("--batch-benchmark-repeats", type=int, default=2)
    command = commands.add_parser("_controller")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--lock-fd", type=int, required=True)
    command.add_argument('--devices', nargs='+')
    command.add_argument('--rank', type=int)
    command.add_argument('--parts', type=int)
    command.add_argument('--batch-reference-rows', type=int)
    command.add_argument('--reuse-only', action='store_true')
    command = commands.add_parser("_worker")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--model", required=True)
    command.add_argument("--rank", type=int, required=True)
    command.add_argument('--device')
    command.add_argument('--part', type=int)
    command.add_argument('--parts', type=int)
    command.add_argument('--batch-reference-rows', type=int)
    command.add_argument('--reuse-only', action='store_true')
    args = parser.parse_args()
    if args.action == "_controller":
        controller(args.output, args.lock_fd, args.devices, args.rank, args.parts, args.batch_reference_rows,
                   reuse_only=args.reuse_only)
    elif args.action == "_worker":
        worker(args.output, args.model, args.rank, args.device, args.part, args.parts, args.batch_reference_rows,
               reuse_only=args.reuse_only)
    elif args.action in ("run", "resume"):
        config = load_config(args.config, model_id=args.model, download_models=not (args.reuse_only or args.local_models),
                             exclude_easy_benchmarks=args.exclude_easy_benchmarks,
                             groups=args.group, all_datasets=args.all)
        launch_config(config, resume=args.action == 'resume', foreground=args.foreground,
                      devices=getattr(args, 'devices', None), rank=getattr(args, 'rank', None),
                      parts=getattr(args, 'parts', None), reference_rows=getattr(args, 'batch_reference_rows', None),
                      reuse_only=args.reuse_only)
    else:
        config = load_config(args.config, exclude_easy_benchmarks=args.exclude_easy_benchmarks,
                             download_models=args.action == "validate" and not args.inputs_only, model_id=args.model,
                             groups=args.group, all_datasets=args.all)
        output = Path(config["output_dir"])
        if args.action == "validate":
            if args.dense_attention_reference and args.batch_reference is None:
                raise ValueError('--dense-attention-reference 要求指定 --batch-reference')
            if args.inputs_only:
                if args.batch_reference is not None or args.batch_benchmark is not None:
                    raise ValueError('--inputs-only 不能与模型前向验证同时使用')
                value = {'scope': scope(config), 'datasets': {item['id']: inputs_identity(item) for item in config['datasets']}}
                print(json.dumps({'state': 'validated_inputs', **value}, ensure_ascii=False), flush=True)
                return
            value = identity(config)
            print(json.dumps({"state": "validated", "scope": value["scope"], "identity_sha256": digest(value)}))
            if args.reuse_coverage:
                from .journal import reuse_coverage
                print(json.dumps({'state': 'reuse_coverage', 'models': reuse_coverage(value)}, ensure_ascii=False), flush=True)
            if args.batch_reference is not None:
                print(json.dumps(validate_batch(config, args.batch_reference, args.dense_attention_reference),
                                 ensure_ascii=False), flush=True)
            if args.batch_benchmark is not None:
                benchmark_batch(config, value, args.batch_benchmark, args.batch_benchmark_rows,
                                args.batch_benchmark_repeats)
        elif args.action == "status":
            print(json.dumps(read_json(output / "status.json"), ensure_ascii=False))
        else:
            with (output / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not configs_compatible_for_resume(read_json(output / 'config.json'), config):
                    raise ValueError("Summary configuration differs from the admitted evaluation")
                result = summarize(output, args.allow_partial)
                print(json.dumps({"state": result["status"], "models": {key: value["rows"] for key, value in result["models"].items()}}))
