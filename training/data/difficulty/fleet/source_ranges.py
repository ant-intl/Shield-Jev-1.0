import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from training.data.storage import read_json, write_json
from training.data.difficulty.storage import scoring_outputs


DEFAULT_WORK_BYTES = 32 * 1024 * 1024


def plan(config):
    config = scoring_outputs(config)
    manifest = read_json(config['manifest'])
    selected = set(config['sources'])
    grouped = defaultdict(list)
    for source in manifest['sources']:
        grouped[source['path']].append(source)
    base = 0
    chunks = []
    files = {}
    for filename, sources in grouped.items():
        total = sum(source['train_rows'] for source in sources)
        if selected.intersection(source['dataset'] for source in sources):
            if len(sources) != 1 or sources[0].get('record_filter'):
                raise ValueError(f'此入口需要独立来源文件：{filename}')
            source = sources[0]
            path = Path(filename)
            stat = path.stat()
            files[source['dataset']] = dict(path=filename, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                             rows=total, domain=source['domain'])
            position = count = 0
            with path.open('rb', buffering=4 * 1024 * 1024) as stream:
                for raw in stream:
                    if count % config['chunk_rows'] == 0:
                        chunks.append(dict(source=source['dataset'], offset=position, idx=base + count, rows=0))
                    chunks[-1]['rows'] += 1
                    position += len(raw)
                    count += 1
            if count != total or position != stat.st_size:
                raise ValueError(f'来源数量或文件长度不同：{filename}')
        base += total
    if set(files) != selected or base != manifest['training_rows']:
        raise ValueError('来源覆盖或训练池规模不同')
    result = dict(config=config, files=files, chunks=chunks)
    target = Path(config['output_dir']) / 'ranges.json'
    if target.exists() and result != read_json(target):
        raise ValueError('已有运行使用不同的配置或来源')
    write_json(target, result)
    return result


def work_units(spec):
    by_source = defaultdict(list)
    for chunk in spec['chunks']:
        by_source[chunk['source']].append(chunk)
    units = []
    for source, chunks in by_source.items():
        file = spec['files'][source]
        with Path(file['path']).open('rb') as stream:
            sample = json.loads(stream.readline())
        candidates = 1 if sample['kind'] == 'noul' else len(sample['options'])
        limit = spec['config'].get('work_bytes', DEFAULT_WORK_BYTES)
        ends = [chunk['offset'] for chunk in chunks[1:]] + [file['bytes']]
        for chunk, end in zip(chunks, ends):
            estimated = (end - chunk['offset']) * candidates
            parts = min(chunk['rows'], max(1, math.ceil(estimated / limit)))
            for part in range(parts):
                skip = chunk['rows'] * part // parts
                rows = chunk['rows'] * (part + 1) // parts - skip
                units.append({**chunk, 'idx': chunk['idx'] + skip, 'skip': skip, 'rows': rows,
                              'parent_rows': chunk['rows'], 'parts': parts, 'part': part,
                              'cost': estimated * rows / chunk['rows']})
    return units


def collect(spec):
    config = scoring_outputs(spec['config'])
    root = Path(config['output_dir'])
    destination = Path(config['annotation_dir'])
    destination.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    pending = destination / 'difficulty.jsonl.pending'
    seen = set()
    with pending.open('wb') as out:
        for chunk in work_units(spec):
            path = root / 'chunks' / f"{chunk['idx']}.jsonl"
            with path.open('rb') as stream:
                rows = 0
                for raw in stream:
                    record = json.loads(raw)
                    key = (record['source_id'], record['id'])
                    if key in seen or key[0] != chunk['source'] or record['idx'] != chunk['idx'] + rows:
                        raise ValueError(f'标注身份或顺序无效：{key}')
                    seen.add(key)
                    out.write(raw)
                    rows += 1
                if rows != chunk['rows']:
                    raise ValueError(f'标注数量不同：{path}')
                counts[chunk['source']] += rows
    if counts != {source: value['rows'] for source, value in spec['files'].items()}:
        raise ValueError('标注来源数量与训练清单不同')
    pending.replace(destination / 'difficulty.jsonl')
    write_json(destination / 'summary.json', dict(status='complete', rows=sum(counts.values()), sources=counts,
                                                   model=spec['config']['baseline']['base']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'collect'])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    if args.action == 'prepare':
        spec = plan(config)
        print({key: value['rows'] for key, value in spec['files'].items()}, flush=True)
    else:
        collect(read_json(Path(config['output_dir']) / 'ranges.json'))
