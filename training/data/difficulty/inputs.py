from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3

from .storage import digest, file_sha, read_json, write_json
from training.data.model_inputs import encoded_lengths, normalize


ROOT = Path(__file__).resolve().parents[3]


def source_identity():
    names = ['core/api.py', 'core/records.py', 'core/decision_protocol.py', 'metrics/metrics.py', 'training/methods/__init__.py',
             'training/methods/openjev/__init__.py', 'training/methods/openjev/model.py',
             'training/methods/v5/v5_runtime.py',
             'training/methods/multi_choice/multi_choice_runtime.py',
             'training/methods/v6/runtime.py', 'training/methods/v7/runtime.py',
             'training/data/abstention_v6.py', 'training/data/materials.py', 'training/data/storage.py',
             'training/data/model_inputs.py',
             'training/methods/common/ppu_fla_l2norm.py']
    names += ['training/data/difficulty/' + name for name in (
        '__init__.py', '__main__.py', 'inputs.py', 'nll.py', 'runner.py',
        'storage.py', 'streaming.py', 'batched.py')]
    return {name: file_sha(ROOT / name) for name in sorted(names)}


def baseline_identity(config):
    proof = read_json(config['baseline']['proof'])
    if (proof['training_updates'] != 0 or not proof['yes_minus_no_head_exact']
            or not proof['all_lora_B_zero']):
        raise ValueError('原始 baseline 初始化证明无效')
    base = Path(config['baseline']['base'])
    for name, expected in proof['base_sha256'].items():
        if file_sha(base / name) != expected:
            raise ValueError('baseline 基座文件发生变化：' + name)
    return {'base_sha256': proof['base_sha256'], 'proof_sha256': file_sha(config['baseline']['proof']),
            'readout': 'pretrained_yes_minus_no', 'training_updates': 0, 'temperature': 1.0}


def database(output, *, writable=False):
    path = Path(output) / 'inputs.sqlite'
    connection = sqlite3.connect(str(path) if writable else f'file:{path}?mode=ro&immutable=1', uri=not writable)
    connection.row_factory = sqlite3.Row
    return connection


def prepared_identity(config):
    output = Path(config['output_dir'])
    identity = read_json(output / 'identity.json')
    if identity['config'] != config or identity['source_sha256'] != source_identity():
        raise ValueError('标注配置或源码发生变化')
    if identity['manifest_sha256'] != file_sha(config['manifest']):
        raise ValueError('来源清单发生变化')
    if identity['index_sha256'] != file_sha(output / 'inputs.sqlite'):
        raise ValueError('原题索引发生变化')
    return identity


def read_record(entry):
    with Path(entry['path']).open('rb') as stream:
        stream.seek(entry['offset'])
        raw = stream.read(entry['size'])
    if hashlib.sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError('原题字节发生变化：' + entry['id'])
    original = json.loads(raw)
    if str(original['id']) != entry['id']:
        raise ValueError('原题身份发生变化')
    return normalize(original)


def prepare(config):
    from transformers import AutoConfig, AutoTokenizer
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline = baseline_identity(config)
        if (output / 'identity.json').exists():
            identity = prepared_identity(config)
            for path, expected in identity['files'].items():
                if file_sha(path) != expected:
                    raise ValueError('训练文件发生变化：' + path)
            return identity
        manifest = read_json(config['manifest'])
        token = AutoTokenizer.from_pretrained(config['baseline']['base'], local_files_only=True)
        model_config = AutoConfig.from_pretrained(config['baseline']['base'], local_files_only=True)
        native = getattr(model_config, 'text_config', model_config).max_position_embeddings
        if config['max_input_tokens'] > native:
            raise ValueError('输入上限超过基座原生窗口')
        binding = {'config': config, 'manifest_sha256': file_sha(config['manifest']),
                   'source_sha256': source_identity(), 'baseline': baseline}
        binding_path = output / 'preparation.json'
        if binding_path.exists() and read_json(binding_path) != binding:
            raise ValueError('输入准备配置或源码发生变化')
        write_json(binding_path, binding)
        connection = database(output, writable=True)
        connection.execute('PRAGMA synchronous=FULL')
        connection.execute('PRAGMA cache_size=-524288')
        connection.execute('PRAGMA temp_store=MEMORY')
        connection.execute('CREATE TABLE IF NOT EXISTS records '
            '(idx INTEGER PRIMARY KEY, uid TEXT UNIQUE NOT NULL, id TEXT NOT NULL, source TEXT NOT NULL, '
            'domain TEXT NOT NULL, task TEXT NOT NULL, kind TEXT NOT NULL, k INTEGER NOT NULL, '
            'path TEXT NOT NULL, offset INTEGER NOT NULL, size INTEGER NOT NULL, sha256 TEXT NOT NULL, '
            'tokens INTEGER NOT NULL, total_tokens INTEGER NOT NULL, rank INTEGER NOT NULL, '
            'supervision TEXT NOT NULL)')
        connection.execute('CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL)')
        connection.commit()
        grouped = {}
        for item in manifest['sources']:
            grouped.setdefault(item['path'], []).append(item)
        count = connection.execute('SELECT count(*) FROM records').fetchone()[0]

        def encode(item):
            original, offset, raw, source, path = item
            record = normalize(original)
            longest, total = encoded_lengths(token, record)
            if longest > config['max_input_tokens']:
                raise ValueError(f"完整输入超过原生窗口：{original['id']}，{longest} tokens")
            return original, offset, raw, source, path, longest, total

        def store(future):
            nonlocal count
            original, offset, raw, source, path, longest, total = future.result()
            metadata = original.get('metadata', {})
            task = metadata.get('question_id', metadata.get('native_task', original.get('task_id', 'all')))
            values = (count, digest([source['dataset'], str(original['id'])]), str(original['id']),
                source['dataset'], source['domain'], str(task), original['kind'], len(original['options']),
                path, offset, len(raw), hashlib.sha256(raw).hexdigest(), longest, total,
                count % len(config['devices']), 'independent_binary' if original['kind'] == 'multi-choice'
                else 'acceptable_label_set' if original['target'] is None else
                'hard_categorical' if max(original['target']) == 1 else 'soft_categorical')
            connection.execute('INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', values)
            count += 1
            if count % 256 == 0:
                connection.commit()
                write_json(output / 'preparation-progress.json', {'rows': count, 'state': 'tokenizing'})

        with ThreadPoolExecutor(max_workers=config['tokenizer_threads']) as pool:
            for path, sources in grouped.items():
                expected = sources[0]['sha256']
                if any(item['sha256'] != expected for item in sources) or file_sha(path) != expected:
                    raise ValueError('训练文件 SHA256 不同：' + path)
                done = connection.execute('SELECT sha256 FROM files WHERE path=?', (path,)).fetchone()
                if done is not None:
                    if done[0] != expected:
                        raise ValueError('已完成文件身份发生变化')
                    continue
                cursor = connection.execute('SELECT max(offset+size) FROM records WHERE path=?', (path,)).fetchone()[0]
                pending = deque()
                with Path(path).open('rb') as stream:
                    stream.seek(cursor or 0)
                    while True:
                        offset = stream.tell()
                        raw = stream.readline()
                        if not raw:
                            break
                        original = json.loads(raw)
                        matches = [item for item in sources if all(original.get(key) == value
                            for key, value in item.get('record_filter', {}).items())]
                        if not matches:
                            continue
                        if len(matches) != 1:
                            raise ValueError('同一原题匹配多个来源条件')
                        pending.append(pool.submit(encode, (original, offset, raw, matches[0], path)))
                        if len(pending) >= 2 * config['tokenizer_threads']:
                            store(pending.popleft())
                    while pending:
                        store(pending.popleft())
                for item in sources:
                    actual = connection.execute('SELECT count(*) FROM records WHERE source=?', (item['dataset'],)).fetchone()[0]
                    if actual != item['train_rows']:
                        raise ValueError(f"来源题数不同：{item['dataset']}，{actual}")
                if file_sha(path) != expected:
                    raise ValueError('输入准备期间训练文件发生变化：' + path)
                connection.execute('INSERT INTO files VALUES (?,?)', (path, expected))
                connection.commit()
                print(json.dumps({'event': 'prepared_file', 'path': path, 'rows': count}), flush=True)
        if count != manifest['training_rows']:
            raise ValueError('全量训练题数与冻结清单不同')
        connection.execute('CREATE INDEX IF NOT EXISTS device_order ON records(rank,idx)')
        connection.execute('CREATE INDEX IF NOT EXISTS source_order ON records(source,idx)')
        connection.commit()
        scope = {'rows': count, 'sources': dict(connection.execute('SELECT source,count(*) FROM records GROUP BY source')),
                 'kinds': dict(connection.execute('SELECT kind,count(*) FROM records GROUP BY kind')),
                 'maximum_input_tokens': connection.execute('SELECT max(tokens) FROM records').fetchone()[0],
                 'ranks': dict(connection.execute('SELECT rank,count(*) FROM records GROUP BY rank'))}
        connection.close()
        identity = {**binding, 'scope': scope, 'files': {path: items[0]['sha256'] for path, items in grouped.items()},
                    'index_sha256': file_sha(output / 'inputs.sqlite')}
        write_json(output / 'identity.json', identity)
        write_json(output / 'preparation-progress.json', {'rows': count, 'state': 'complete'})
        return identity
