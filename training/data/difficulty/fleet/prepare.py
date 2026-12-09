import argparse
from collections import defaultdict
import fcntl
from importlib.metadata import version
import hashlib
import heapq
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile

from ..inputs import ROOT, normalize
from ..nll import measure
from ..runner import commits
from ..storage import digest, file_sha, load_config, read_json, write_json
from ..streaming import records


def cache_input_ranges(config, layout, verify_only=False):
    """从原始文件范围恢复冻结输入，并校验完整字节、行数和摘要。"""
    source_rows = defaultdict(int)
    manifest = read_json(config['manifest'])
    root = Path(layout['input_directory'])
    cache = Path(layout['local_directory'])
    if layout['version'] != 1 or not root.is_absolute() or not cache.is_absolute():
        raise ValueError('输入范围清单或缓存目录无效')
    for source in manifest['sources']:
        logical = Path(source['path'])
        if logical.parent != root:
            continue
        entry = layout['files'][logical.name]
        if entry['sha256'] != source['sha256']:
            raise ValueError(f'字节范围与冻结输入的摘要不同：{logical}')
        source_rows[logical] += source['train_rows']
    for logical, rows in source_rows.items():
        entry = layout['files'][logical.name]
        expected = entry['sha256']
        if rows != entry['rows'] or not entry['ranges']:
            raise ValueError(f'冻结输入行数或字节范围无效：{logical}')
        cache.mkdir(parents=True, exist_ok=True)
        if cache.stat().st_dev == root.stat().st_dev:
            raise ValueError(f'输入缓存与共享数据位于同一文件系统：{cache}')
        destination = cache / (expected + '.jsonl')
        if logical.is_symlink() and logical.readlink() != destination:
            raise ValueError(f'冻结输入链接指向未知文件：{logical}')
        with destination.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not verify_only and destination.exists() and file_sha(destination) == expected:
                continue
            checksum = hashlib.sha256()
            size = line_count = 0
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                pending = Path(temporary) / 'input.jsonl'
                with pending.open('xb') as out:
                    for span in entry['ranges']:
                        remaining = span['bytes']
                        if remaining <= 0 or span['offset'] < 0:
                            raise ValueError(f'原始文件范围无效：{span}')
                        with Path(span['path']).open('rb') as stream:
                            stream.seek(span['offset'])
                            while remaining:
                                block = stream.read(min(remaining, 8 * 1024 * 1024))
                                if not block:
                                    raise EOFError(span['path'])
                                out.write(block)
                                checksum.update(block)
                                line_count += block.count(b'\n')
                                size += len(block)
                                remaining -= len(block)
                    out.flush()
                    os.fsync(out.fileno())
                if (checksum.hexdigest(), size, line_count) != (expected, entry['bytes'], rows):
                    raise ValueError(f'本地输入与冻结文件不同：{logical}')
                if verify_only:
                    if not logical.is_symlink() and file_sha(logical) != expected:
                        raise ValueError(f'现有共享输入与清单不同：{logical}')
                else:
                    pending.replace(destination)
        print(json.dumps({'input': str(logical), 'sha256': expected, 'rows': rows, 'bytes': size}), flush=True)


def bundle_source(root, *, source_root=ROOT, overrides=None):
    root = Path(root).resolve()
    origin = Path(source_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    trees = ['core', 'metrics', 'training', 'evaluators', 'clients', 'rewards']
    names = set()
    for tree in trees:
        names.update(str(path.relative_to(origin)) for path in (origin / tree).rglob('*.py'))
    files = {name: Path((overrides or {}).get(name, origin / name)) for name in names}
    hashes = {name: file_sha(files[name]) for name in sorted(names)}
    source_root = root / 'sources' / digest({'format': 2, 'files': hashes})
    source_root.mkdir(parents=True, exist_ok=True)
    source_archive = source_root / 'source.tar.gz'
    if not source_archive.exists():
        with tarfile.open(source_archive, 'w:gz', compresslevel=1, dereference=True) as archive:
            for name in sorted(names):
                archive.add(files[name], arcname=name, recursive=False)
    code = source_root / 'code'
    for name, path in files.items():
        destination = code / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path != destination:
            shutil.copy2(path, destination)
    write_json(source_root / 'receipt.json', {'files': hashes, 'archive_sha256': file_sha(source_archive)})
    return {'source_archive': str(source_archive), 'source_sha256': file_sha(source_archive),
            'source_files': hashes, 'source_root': str(code)}


def bundle(config, deployment):
    from ..batched import PROFILE, execution
    root = Path(config['output_dir']) / 'fleet'
    source = bundle_source(root)
    runtime_archive = root / 'runtime.tar.gz'
    if not runtime_archive.exists():
        site = Path(sys.prefix) / f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        pending = runtime_archive.with_suffix('.pending')
        with tarfile.open(pending, 'w:gz', compresslevel=1) as archive:
            archive.add(site, arcname=f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages')
        pending.replace(runtime_archive)
    packages = {name: version(name) for name in ('torch', 'transformers', 'peft', 'fla-core',
        'triton', 'tokenizers', 'safetensors', 'numpy', 'pydantic', 'jinja2')}
    value = {'version': 2, 'root': str(ROOT), 'output_dir': str(root), 'model_config': config,
        'execution': execution(config), 'profile': PROFILE, 'packages': packages,
        'python_major_minor': list(sys.version_info[:2]), **source,
        'runtime_archive': str(runtime_archive), 'runtime_sha256': file_sha(runtime_archive),
        'fixture': str(Path(config['output_dir']) / 'verification/batch-numerics.json'),
        'fixture_sha256': file_sha(Path(config['output_dir']) / 'verification/batch-numerics.json'),
        **{key: deployment[key] for key in ('image', 'user_number', 'resource_project', 'dima',
                                           'data_store', 'resources', 'gpu_name')}}
    write_json(root / 'admission.json', value)
    print(json.dumps({'event': 'bundle_ready', 'runtime_bytes': runtime_archive.stat().st_size,
        'source_files': len(source['source_files']), 'manifest': str(root / 'admission.json')}, ensure_ascii=False), flush=True)


def submit_package(builder, source, *, dima):
    from training.runtime.sdk_package import submit_package as submit
    return submit(builder, source, dima=dima)


def resubmit_package(configuration, snapshot, prior_id, dima, *, command=None):
    from training.runtime.sdk_package import build_job, job_status
    configuration = Path(configuration).resolve()
    path = configuration.with_suffix('.submission.json')
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = path.with_suffix('.submitting.json')
        if pending.exists():
            raise RuntimeError(f'历史作业提交状态待核实：{pending}')
        previous = read_json(path)
        if str(previous['record_id']) != str(prior_id):
            raise ValueError('此任务已有新的提交回执')
        if job_status(prior_id) not in ('failed', 'killed'):
            raise ValueError('只有已终止的失败任务可以重新提交')
        config = read_json(configuration)
        source = read_json(snapshot)
        root = Path(source['source_root'])
        env = dict(previous.get('envs') or config['envs'])
        command = command or previous.get('command') or config['command']
        if not env.get('NLL_SOURCE'):
            project = str(Path(config['main_file']).parents[3])
            original = 'cd ' + project + ';'
            if command.count(original) != 1:
                raise ValueError('未识别冻结作业的源码目录')
            command = command.replace(original, 'export PYTHONPATH="$NLL_SOURCE" SHIELD_JEV_SOURCE_ROOT="$NLL_SOURCE"; cd "$NLL_SOURCE";')
        mount = next(Path(store['mount_point']) for store in config['data_stores']
                     if root.resolve().is_relative_to(Path(store['mount_point']).resolve()))
        env['NLL_SOURCE'] = str(mount / root.resolve().relative_to(mount.resolve()))
        config.update(source_root=str(root), main_file=str(root/'training/data/difficulty/batched.py'),
                      target_dir_name=str(Path(config['target_dir_name']) / ('after-' + str(prior_id))),
                      command=command, envs=env)
        builder = build_job(config)
        write_json(pending, {'name': config['name'], 'previous_record_id': str(prior_id)})
        record, _ = submit_package(builder, source, dima=dima)
        if not record:
            raise RuntimeError('平台未返回作业编号')
        receipt = dict(previous, record_id=str(record), configuration=str(configuration), command=command,
                       envs=env, source_root=env['NLL_SOURCE'], source_archive_sha256=source['source_sha256'],
                       previous_submission=previous)
        write_json(path, receipt)
        pending.unlink()
        print('SUBMITTED', configuration.name, record, flush=True)
        return receipt


def plan(config, shards, deployment):
    import numpy as np
    from ..batched import execution, folder
    root = Path(config['output_dir']) / 'fleet'
    common = read_json(root / 'admission.json')
    if common['execution'] != execution(config):
        raise ValueError('分片准备源码与已准备运行包不同')
    if read_json(root / 'admission/result.json')['status'] != 'passed':
        raise ValueError('分片准备要求远程真实GPU验收通过')
    from training.data.storage import merged_data_directory
    data = merged_data_directory(deployment['data_dir'])
    data.mkdir(parents=True, exist_ok=True)
    destination = data / 'inputs.sqlite'
    if destination.exists() or (root / 'campaign.json').exists():
        raise FileExistsError('冻结分片已经存在')
    base = folder(config)
    with (base / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bound = read_json(base / 'identity.json')
        done, prefix = {}, []
        for rank in range(len(config['devices'])):
            location = base / 'workers' / f'{rank:03d}'
            count = 0
            for batch, path in zip(commits(location, digest(bound)), sorted(location.glob('[0-9]*.json')), strict=True):
                for row in batch['records']:
                    if row['idx'] in done or row['execution_sha256'] != digest(common['execution']):
                        raise ValueError('复用预测身份重复或执行版本不同')
                    if any(row[key] != value for key, value in measure(row, row['logits']).items()):
                        raise ValueError('复用预测NLL复算不同')
                    done[row['idx']] = (row['uid'], row['input_sha256'],
                        digest({key: row[key] for key in ('kind', 'target', 'labels', 'answer_keys')}))
                    count += 1
                prefix.append({'path': str(path), 'sha256': file_sha(path), 'rows': len(batch['records'])})
            if count != read_json(location / 'progress.json')['committed']:
                raise ValueError('停机进度与原始提交批次数量不同')
        total = read_json(config['manifest'])['training_rows']
        lengths = np.zeros((total, 2), dtype=np.int64)
        seen = np.zeros(total, dtype=bool)
        reference = Path(deployment['cost_reference'])
        checksum = hashlib.sha256()
        with (reference / 'difficulty.jsonl').open('rb', buffering=8388608) as stream:
            for raw in stream:
                checksum.update(raw)
                row = json.loads(raw)
                index = row['idx']
                if seen[index]:
                    raise ValueError('9B计算量参考序号重复')
                seen[index] = True
                lengths[index] = (row['input_tokens'], row['total_input_tokens'])
        if not seen.all() or checksum.hexdigest() != read_json(reference / 'summary.json')['output_sha256']:
            raise ValueError('9B计算量参考身份不同')
        temporary = data / 'inputs.pending.sqlite'
        connection = sqlite3.connect(temporary)
        connection.execute('PRAGMA journal_mode=OFF')
        connection.execute('PRAGMA temp_store=MEMORY')
        connection.execute('CREATE TABLE records (idx INTEGER PRIMARY KEY, uid TEXT UNIQUE, id TEXT, '
            'source TEXT, domain TEXT, task TEXT, kind TEXT, k INTEGER, path TEXT, offset INTEGER, '
            'size INTEGER, sha256 TEXT, label_sha256 TEXT, shard INTEGER)')
        pending, blocks, buffers, found = [], [], defaultdict(list), 0
        for entry, original in records({**config, 'devices': ['cuda:0']}, 0):
            index = entry['idx']
            normalized = normalize(original)
            label_sha = digest({key: normalized[key] for key in ('kind', 'target', 'labels', 'answer_keys')})
            reused = index in done
            if reused and done[index] != (entry['uid'], entry['sha256'], label_sha):
                raise ValueError('复用预测与原始题目、候选或标签不同')
            pending.append(tuple(entry[key] for key in ('idx', 'uid', 'id', 'source', 'domain', 'task',
                'kind', 'k', 'path', 'offset', 'size', 'sha256')) + (label_sha, -1 if reused else None))
            if not reused:
                longest, tokens = lengths[index]
                cost = float(tokens) * (1 + float(longest) / 32768)
                key = (entry['source'], entry['task'], entry['kind'], entry['k'])
                buffers[key].append((index, cost))
                if len(buffers[key]) >= 64:
                    block = buffers.pop(key)
                    blocks.append((sum(item[1] for item in block), [item[0] for item in block]))
            found += 1
            if len(pending) >= 4096:
                connection.executemany('INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', pending)
                pending.clear()
        if pending:
            connection.executemany('INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', pending)
        for block in buffers.values():
            blocks.append((sum(item[1] for item in block), [item[0] for item in block]))
        if found != total:
            raise ValueError('原始全量覆盖不完整')
        loads = [(0.0, shard) for shard in range(shards)]
        heapq.heapify(loads)
        for cost, indices in sorted(blocks, reverse=True):
            load, shard = heapq.heappop(loads)
            connection.executemany('UPDATE records SET shard=? WHERE idx=?', [(shard, index) for index in indices])
            heapq.heappush(loads, (load + cost, shard))
        connection.execute('CREATE INDEX shard_order ON records(shard,idx)')
        counts = dict(connection.execute('SELECT shard,count(*) FROM records GROUP BY shard'))
        if sum(counts.values()) != total or counts.get(-1, 0) != len(done) or None in counts:
            raise ValueError('分片互斥及复用覆盖检查失败')
        connection.commit()
        connection.close()
        temporary.replace(destination)
        destination.chmod(0o444)
        value = {**common, 'index': str(destination), 'index_sha256': file_sha(destination),
            'rows': total, 'reused_rows': len(done), 'remaining_rows': total - len(done),
            'base_identity_sha256': digest(bound), 'prefix_batches': prefix,
            'shards': [{'id': shard, 'rows': counts[shard], 'estimated_work': dict((s, c) for c, s in loads)[shard],
                'placement': 'local' if shard < 4 else 'remote'} for shard in range(shards)]}
        write_json(root / 'campaign.json', value)
        write_json(data / 'manifest.json', {'campaign_sha256': file_sha(root / 'campaign.json'),
            'input_manifest_sha256': file_sha(config['manifest']), 'index_sha256': value['index_sha256'],
            'rows': total, 'reused_rows': len(done), 'shards': value['shards']})
        print(json.dumps({'event': 'plan_ready', 'rows': total, 'reused': len(done),
            'remaining': total - len(done), 'shards': shards}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--fleet-config', type=Path)
    parser.add_argument('--input-ranges', type=Path)
    parser.add_argument('--action', choices=('bundle', 'plan', 'cache-inputs', 'verify-inputs'), required=True)
    parser.add_argument('--shards', type=int, default=32)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.action in ('cache-inputs', 'verify-inputs'):
        if args.input_ranges is None:
            parser.error('本地输入准备需要 --input-ranges')
        cache_input_ranges(config, read_json(args.input_ranges), verify_only=args.action == 'verify-inputs')
        return
    if args.fleet_config is None:
        parser.error('作业规划需要 --fleet-config')
    deployment = read_json(args.fleet_config)
    from training.data.difficulty.storage import scoring_outputs
    config = scoring_outputs(config)
    bundle(config, deployment) if args.action == 'bundle' else plan(config, args.shards, deployment)


if __name__ == '__main__':
    main()
