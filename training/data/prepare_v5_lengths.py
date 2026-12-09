import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_hash(path):
    return sha256(Path(path))


def initialize(model):
    from transformers import AutoTokenizer
    from training.methods.shield_jev.prompt import render_prompt
    from training.data.launch_data import normalize_case
    global TOKENIZER, RENDER, NORMALIZE
    TOKENIZER = AutoTokenizer.from_pretrained(model, local_files_only=True)
    RENDER, NORMALIZE = render_prompt, normalize_case


def inspect(lines):
    output = []
    for line in lines:
        row = NORMALIZE(json.loads(line), 'train.jsonl')
        output.append((row['id'], len(RENDER(TOKENIZER, row)[0])))
    return output


def prepare(args):
    source, destination = Path(args.source), Path(args.output)
    receipt = json.loads((source.parent / 'preparation.json').read_text())
    expected = receipt['files']['train.jsonl']
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash, ids_hash = hashlib.sha256(), hashlib.sha256()
    count, maximum = 0, 0
    began = reported = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='.' + destination.name + '-', dir=destination.parent) as temporary:
        stage = Path(temporary)
        lengths = np.lib.format.open_memmap(stage / 'lengths.npy', mode='w+', dtype=np.int32,
                                          shape=(expected['rows'],))
        def consume(future, length_array):
            nonlocal count, maximum, reported
            for identifier, length in future.result():
                if count >= len(length_array) or not 1 <= length <= args.max_length:
                    raise ValueError(f'训练输入数量或完整长度不符合清单：{identifier} / {length}')
                length_array[count] = length
                count += 1
                maximum = max(maximum, length)
                ids_hash.update(identifier.encode() + b'\n')
            if time.monotonic() - reported >= 15:
                reported = time.monotonic()
                print(json.dumps({'event': 'length_cache_progress', 'rows': count,
                                  'elapsed_seconds': reported - began}), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(args.model,)) as executor:
            pending, chunk = deque(), []
            with source.open('rb') as stream:
                for raw in stream:
                    source_hash.update(raw)
                    if not raw.strip():
                        continue
                    chunk.append(raw)
                    if len(chunk) == 128:
                        if len(pending) >= args.workers * 2:
                            consume(pending.popleft(), lengths)
                        pending.append(executor.submit(inspect, chunk))
                        chunk = []
                if chunk:
                    pending.append(executor.submit(inspect, chunk))
                while pending:
                    consume(pending.popleft(), lengths)
        if count != expected['rows'] or source_hash.hexdigest() != expected['sha256']:
            raise ValueError('训练文件与冻结清单不一致')
        lengths.flush()
        del lengths
        manifest = {'protocol': 'v5-complete-input-lengths-v1', 'rows': count,
                    'source_sha256': source_hash.hexdigest(), 'source_ids_sha256': ids_hash.hexdigest(),
                    'lengths_sha256': file_hash(stage / 'lengths.npy'), 'maximum_tokens': maximum,
                    'max_length': args.max_length,
                    'renderer_sha256': file_hash(Path(__file__).parents[1] / 'methods/v3/method.py'),
                    'tokenizer_sha256': file_hash(Path(args.model) / 'tokenizer.json')}
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        stage.rename(destination)
    print(json.dumps({'event': 'length_cache_complete', 'output': str(destination), **manifest}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=16384)
    args = parser.parse_args()
    if args.workers < 1 or args.max_length < 1:
        parser.error('workers 和 max-length 必须为正数')
    prepare(args)


if __name__ == '__main__':
    main()
