import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

KINDS = {'choice', 'multi-choice', 'noul', 'score'}
COMPILED_FIELDS = {'id', 'state', 'question', 'kind', 'options', 'target'}
TYPED_FIELDS = {'id', 'state', 'question'}
METADATA_NAMES = {'manifest', 'conversion', 'catalog', 'verification', 'taxonomy',
                  'training-inputs', 'ready', 'configuration', 'preparation'}


def value_type(value):
    return type(value).__name__


def has_content(value):
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(has_content(item) for item in value.values())
    if isinstance(value, list):
        return any(has_content(item) for item in value)
    return value is not None


def empty_kind(row):
    if 'state' not in row:
        return 'missing'
    value = row['state']
    if value is None:
        return 'null'
    if value == '':
        return 'empty_string'
    if isinstance(value, str) and not value.strip():
        return 'whitespace'
    if isinstance(value, dict) and not value:
        return 'empty_object'
    if isinstance(value, list) and not value:
        return 'empty_array'
    if not has_content(value):
        return 'nested_empty'
    return 'populated'


def signature(row):
    return '|'.join(key + ':' + value_type(row[key]) for key in sorted(row))


def count_shape(counter, shape):
    counter[shape if shape in counter or len(counter) < 128 else '<additional_shapes>'] += 1


def row_format(row):
    if 'questions' in row:
        return 'request_cases'
    if isinstance(row.get('question'), dict):
        return 'typed'
    if ('state' in row and 'question' in row) or {'kind', 'options', 'target'} <= row.keys():
        return 'compiled'
    return 'native'


def source_name(row, path):
    metadata = row.get('metadata')
    metadata = metadata if isinstance(metadata, dict) else {}
    return str(row.get('source_id') or metadata.get('source_id')
               or metadata.get('dataset') or row.get('source') or path.parent.name)


def open_binary(path):
    return gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb')


def read_records(path, start=None, end=None):
    import ijson
    import orjson

    if start is not None:
        with path.open('rb') as stream:
            if start:
                stream.seek(start - 1)
                if stream.read(1) != b'\n':
                    stream.readline()
            while stream.tell() < end:
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    yield orjson.loads(line)
        return
    suffix = path.suffix
    inner = Path(path.stem).suffix if suffix == '.gz' else suffix
    if inner == '.parquet':
        import pyarrow.parquet as parquet

        for batch in parquet.ParquetFile(path).iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                if 'state_json' in row:
                    row['state'] = orjson.loads(row.pop('state_json'))
                if 'metadata_json' in row:
                    row['metadata'] = orjson.loads(row.pop('metadata_json'))
                yield row
        return
    if inner in ('.csv', '.tsv'):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            yield from csv.DictReader(stream, delimiter='\t' if inner == '.tsv' else ',')
        return
    with open_binary(path) as stream:
        first = next(ijson.parse(stream, multiple_values=True), None)
    if first is None:
        return
    if first[1] == 'start_array':
        with open_binary(path) as stream:
            yield from ijson.items(stream, 'item', use_float=True)
    elif inner == '.jsonl':
        with open_binary(path) as stream:
            for line in stream:
                if line.strip():
                    yield orjson.loads(line)
    elif first[1] == 'start_map':
        with open_binary(path) as stream:
            for row in ijson.items(stream, '', use_float=True, multiple_values=True):
                # 使用 JSON 库读取连续对象，兼容以 .json 命名的 JSONL 文件。
                if row.get('protocol') in ('score-distribution-jsonl-v1', 'decision-distribution-jsonl-v1'):
                    continue
                arrays = [key for key in ('data', 'records', 'examples', 'items')
                          if isinstance(row.get(key), list)]
                if len(arrays) == 1 and not {'state', 'question', 'questions'} & row.keys():
                    yield from row[arrays[0]]
                else:
                    yield row
    else:
        with open_binary(path) as stream:
            yield from ijson.items(stream, '', use_float=True, multiple_values=True)


def findings(row, form):
    issues = []
    if form == 'native':
        return issues
    empty = empty_kind(row)
    if empty != 'populated':
        issues.append('state_' + empty)
    if 'state' in row and not isinstance(row['state'], (str, dict, list)):
        issues.append('state_invalid_type')
    if isinstance(row.get('state'), str) and row['state'].strip() in ('{}', '[]', 'null', '""'):
        issues.append('state_serialized_empty')
    required = COMPILED_FIELDS if form == 'compiled' else TYPED_FIELDS if form == 'typed' else {'state', 'questions'}
    issues.extend('missing_' + field for field in sorted(required - row.keys()))
    question = row.get('question')
    if form == 'compiled':
        if not isinstance(question, str) or not question.strip():
            issues.append('question_invalid_or_empty')
        kind, options = row.get('kind'), row.get('options')
        if kind not in KINDS:
            issues.append('kind_invalid')
        if not isinstance(options, list) or not options:
            issues.append('options_invalid_or_empty')
        elif any(not isinstance(value, str) or not value.strip() for value in options):
            issues.append('option_invalid_or_empty')
        elif len(set(options)) != len(options):
            issues.append('options_duplicate')
        if kind == 'noul' and options != ['no', 'yes']:
            issues.append('noul_options_invalid')
        target = row.get('target')
        if (not isinstance(target, list) or not isinstance(options, list)
                or len(target) != len(options) or not target
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       or not 0 <= value <= 1 for value in target)):
            issues.append('target_invalid')
        elif kind == 'multi-choice':
            if any(value not in (0, 1) for value in target):
                issues.append('target_not_multihot')
        elif not math.isclose(sum(target), 1, abs_tol=1e-6):
            issues.append('target_not_normalized')
    elif form == 'typed':
        if not has_content(question.get('instructions')):
            issues.append('question_instructions_empty')
        kind = question.get('type')
        if kind not in KINDS:
            issues.append('kind_invalid')
        criteria = question.get('criteria')
        if kind in ('choice', 'multi-choice') and (not isinstance(criteria, dict) or not criteria):
            issues.append('criteria_invalid')
        elif kind == 'score' and (not isinstance(criteria, list) or not 2 <= len(criteria) <= 10):
            issues.append('criteria_invalid')
        if 'label' not in row and 'labels' not in row and 'target' not in row and 'gold' not in row:
            issues.append('supervision_missing')
    if form in ('compiled', 'typed'):
        for key in ('id',):
            if not isinstance(row.get(key), str) or not row[key].strip():
                issues.append(key + '_invalid_or_empty')
    return issues


def brief(value, limit=700):
    text = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return text[:limit]


def audit_file(specification):
    path = Path(specification['path'])
    before = path.stat()
    groups, total = {}, 0
    digest = hashlib.sha256()
    # 小文件记录完整哈希；大文件保持一次解析遍历，另记录文件身份。
    if before.st_size <= 128 * 1024 * 1024:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        sha256 = digest.hexdigest()
    else:
        sha256 = None
    for index, row in enumerate(read_records(path, specification.get('start'), specification.get('end')), 1):
        total = index
        if not isinstance(row, dict):
            key = (path.parent.name, path.stem, 'native')
            if key not in groups:
                groups[key] = {'source': key[0], 'split': key[1], 'format': 'native', 'rows': 0,
                               'schemas': Counter(), 'state_types': Counter(), 'state_shapes': Counter(),
                               'state_status': Counter(), 'question_shapes': Counter(), 'kinds': Counter(),
                               'issues': Counter(), 'examples': {}, 'first_record':
                               {'row': index, 'id': None, 'fields': ['<root:' + value_type(row) + '>'],
                                'native_preview': brief(row)}}
            group = groups[key]
            group['rows'] += 1
            group['schemas']['<root:' + value_type(row) + '>'] += 1
            group['state_types']['missing'] += 1
            group['state_status']['missing'] += 1
            continue
        form = row_format(row)
        metadata = row.get('metadata')
        metadata = metadata if isinstance(metadata, dict) else {}
        split = str(row.get('split') or metadata.get('split') or path.stem)
        key = (source_name(row, path), split, form)
        if key not in groups:
            groups[key] = {'source': key[0], 'split': split, 'format': form, 'rows': 0,
                           'schemas': Counter(), 'state_types': Counter(), 'state_shapes': Counter(),
                           'state_status': Counter(), 'question_shapes': Counter(), 'kinds': Counter(),
                           'issues': Counter(), 'examples': {}, 'first_record': None}
        group = groups[key]
        group['rows'] += 1
        count_shape(group['schemas'], signature(row))
        state = row.get('state')
        group['state_types'][value_type(state) if 'state' in row else 'missing'] += 1
        group['state_status'][empty_kind(row)] += 1
        if isinstance(state, dict):
            count_shape(group['state_shapes'], signature(state))
        question = row.get('question')
        if isinstance(question, dict):
            count_shape(group['question_shapes'], signature(question))
        group['kinds'][str(question.get('type') if isinstance(question, dict) else row.get('kind'))] += 1
        issues = findings(row, form)
        for issue in issues:
            group['issues'][issue] += 1
        interesting = issues or (['native_structure'] if form == 'native' else [])
        needed = [issue for issue in interesting
                  if len(group['examples'].get(issue, [])) < specification['examples']]
        if group['first_record'] is None or needed:
            example = {'row': index, 'id': row.get('id'), 'state': brief(state),
                       'question': brief(question), 'fields': sorted(row)}
            if group['first_record'] is None:
                group['first_record'] = example
            for issue in needed:
                group['examples'].setdefault(issue, []).append(example)
        if index % 500000 == 0:
            print(json.dumps({'event': 'progress', 'path': str(path), 'rows': index}), flush=True)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('Input changed during audit: ' + str(path))
    return {'path': str(path), 'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns,
            'sha256': sha256, 'rows': total, 'groups': list(groups.values()),
            'chunk_start': specification.get('start', 0)}


def discover(roots):
    files, excluded = {}, []
    for root in map(Path, roots):
        if not root.exists():
            raise FileNotFoundError(root)
        print(json.dumps({'event': 'inventory_root', 'path': str(root)}), flush=True)
        def record_paths():
            def walk_error(error):
                raise error

            for directory, directories, names in os.walk(root, onerror=walk_error):
                for name in list(directories):
                    if name in ('images', 'official_support'):
                        directories.remove(name)
                        excluded.append({'path': str(Path(directory) / name), 'reason': 'media_or_source_support'})
                for name in names:
                    yield Path(directory) / name

        paths = [root] if root.is_file() else record_paths()
        for path in paths:
            relative = path.relative_to(root) if root.is_dir() else Path(path.name)
            metadata = (path.stem in METADATA_NAMES or path.name.startswith(('supplement-manifest-', 'skill_', 'reviewed-training-reference'))
                        or path.name.endswith('.schema.json'))
            inner = Path(path.stem).suffix if path.suffix == '.gz' else path.suffix
            supported = inner in {'.jsonl', '.json', '.parquet', '.csv', '.tsv'}
            support = 'official_support' in relative.parts
            if metadata or not supported or support:
                excluded.append({'path': str(path),
                                 'reason': 'source_support' if support else 'metadata' if metadata else 'non_record_format'})
                continue
            if path.is_symlink():
                excluded.append({'path': str(path), 'reason': 'symbolic_link', 'target': str(path.resolve())})
                continue
            resolved = str(path.resolve())
            if resolved not in files:
                files[resolved] = {'path': str(path), 'bytes': path.stat().st_size}
    return sorted(files.values(), key=lambda item: -item['bytes']), excluded


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def merge_chunks(parts, examples):
    if len({(part['bytes'], part['mtime_ns']) for part in parts}) != 1:
        raise RuntimeError('Input changed between audit chunks: ' + parts[0]['path'])
    groups, offset = {}, 0
    for part in sorted(parts, key=lambda item: item['chunk_start']):
        seen_examples = set()
        for current in part['groups']:
            key = (current['source'], current['split'], current['format'])
            for record in [current['first_record'], *[r for values in current['examples'].values() for r in values]]:
                if record is not None and id(record) not in seen_examples:
                    seen_examples.add(id(record))
                    record['row'] += offset
            if key not in groups:
                groups[key] = current
                continue
            previous = groups[key]
            previous['rows'] += current['rows']
            for field in ('schemas', 'state_types', 'state_shapes', 'state_status', 'question_shapes', 'kinds', 'issues'):
                counts = Counter(previous[field])
                counts.update(current[field])
                previous[field] = counts
            for issue, records in current['examples'].items():
                previous['examples'][issue] = (previous['examples'].get(issue, []) + records)[:examples]
        offset += part['rows']
    result = dict(parts[0], rows=offset, groups=list(groups.values()))
    result.pop('chunk_start')
    return result


def work_items(files, examples, chunk_bytes):
    import ijson

    for item in files:
        path = Path(item['path'])
        split = False
        if path.suffix == '.jsonl' and item['bytes'] > chunk_bytes:
            with path.open('rb') as stream:
                first = next(ijson.parse(stream, multiple_values=True), None)
            split = first is not None and first[1] == 'start_map'
        if split:
            count = math.ceil(item['bytes'] / chunk_bytes)
            for start in range(0, item['bytes'], chunk_bytes):
                yield {**item, 'examples': examples, 'start': start,
                       'end': min(start + chunk_bytes, item['bytes']), 'chunks': count}
        else:
            yield {**item, 'examples': examples, 'chunks': 1}


def summarize(directory, output, training_manifest=None):
    inventory = json.loads((directory / 'inventory.json').read_text())
    completed = json.loads((directory / 'summary.json').read_text())
    results = [json.loads(line) for line in (directory / 'files.jsonl').read_text().splitlines()]
    paths = {item['path'] for item in results}
    if (paths != {item['path'] for item in inventory['files']}
            or len(paths) != len(results) or completed['files'] != len(results)):
        raise ValueError('Cannot summarize an incomplete or repeated file audit')
    output.mkdir(parents=True, exist_ok=False)
    sources, examples = {}, []
    for result in results:
        path = Path(result['path'])
        parts = path.parts
        if '/data/jev/' in str(path):
            scope = 'data/jev/' + parts[parts.index('jev') + 1]
        elif 'jev_bench' in parts:
            scope = 'benchmark/jev_bench/' + parts[parts.index('jev_bench') + 1]
        else:
            scope = 'benchmark/' + parts[parts.index('benchmark') + 1]
        for group in result['groups']:
            source = group['source'] if 'source_id' in group['first_record']['fields'] else path.parent.name
            key = (scope, source, group['split'], group['format'])
            if key not in sources:
                sources[key] = {'scope': scope, 'source': key[1], 'split': key[2], 'format': key[3],
                                'rows': 0, 'state_status': Counter(), 'issues': Counter(),
                                'schemas': Counter(), 'state_types': Counter(), 'state_shapes': Counter(),
                                'question_shapes': Counter(), 'files': set()}
            entry = sources[key]
            entry['rows'] += group['rows']
            entry['files'].add(str(path))
            for field in ('state_status', 'issues', 'schemas', 'state_types', 'state_shapes', 'question_shapes'):
                entry[field].update(group[field])
            for issue, records in group['examples'].items():
                for record in records:
                    examples.append({'path': str(path), 'source': source, 'split': group['split'],
                                     'format': group['format'], 'issue': issue, **record})
    source_rows = []
    scopes = {}
    for key in sorted(sources):
        entry = sources[key]
        entry['files'] = sorted(entry['files'])
        source_rows.append(entry)
        scope = scopes.setdefault(entry['scope'], {'rows': 0, 'formats': Counter(),
                                                   'state_status': Counter(), 'issues': Counter()})
        scope['rows'] += entry['rows']
        scope['formats'][entry['format']] += entry['rows']
        scope['state_status'].update(entry['state_status'])
        scope['issues'].update(entry['issues'])
    write_json(output / 'sources.json', source_rows)
    write_json(output / 'summary.json', {**completed, 'scopes': scopes})
    with (output / 'sources.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scope', 'source', 'split', 'format', 'rows', 'state_populated',
                         'state_empty', 'state_missing', 'state_types', 'record_schemas', 'files'])
        for entry in source_rows:
            status = entry['state_status']
            writer.writerow([entry['scope'], entry['source'], entry['split'], entry['format'], entry['rows'],
                             status.get('populated', 0), sum(value for name, value in status.items()
                                                           if name not in ('populated', 'missing')),
                             status.get('missing', 0), json.dumps(entry['state_types']), len(entry['schemas']),
                             json.dumps(entry['files'], ensure_ascii=False)])
    with (output / 'examples.jsonl').open('w') as stream:
        for example in examples:
            stream.write(json.dumps(example, ensure_ascii=False) + '\n')
    if training_manifest is not None:
        manifest = json.loads(training_manifest.read_text())
        by_path = {item['path']: item for item in results}
        training, discrepancies = [], []
        for source in manifest['sources']:
            result = by_path[source['path']]
            groups = result['groups']
            selected = source.get('record_filter')
            if selected is not None:
                if set(selected) != {'source_id'}:
                    raise ValueError('Unsupported training record filter')
                groups = [group for group in groups if group['source'] == selected['source_id']]
            count = sum(group['rows'] for group in groups)
            states, issues = Counter(), Counter()
            for group in groups:
                states.update(group['state_status'])
                issues.update(group['issues'])
            training.append({'source': source['dataset'], 'path': source['path'], 'rows': count,
                             'expected_rows': source['train_rows'], 'state_status': states, 'issues': issues,
                             'expected_sha256': source['sha256'], 'observed_sha256': result['sha256']})
            if count != source['train_rows']:
                discrepancies.append({'source': source['dataset'], 'reason': 'row_count_changed'})
            if result['sha256'] is not None and result['sha256'] != source['sha256']:
                discrepancies.append({'source': source['dataset'], 'reason': 'sha256_changed'})
        write_json(output / 'current-training.json', {'sources': len(training),
                                                     'rows': sum(item['rows'] for item in training),
                                                     'discrepancies': discrepancies, 'details': training})


def main():
    parser = argparse.ArgumentParser(description='逐文件核查材料字段、题目结构和候选监督。')
    parser.add_argument('--root', action='append', type=Path)
    parser.add_argument('--summarize', type=Path)
    parser.add_argument('--training-manifest', type=Path)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--chunk-bytes', type=int, default=512 * 1024 * 1024)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--examples', type=int, default=2)
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    if args.summarize is not None:
        if args.root or args.inventory_only:
            raise ValueError('Summary mode takes completed audit files only')
        summarize(args.summarize, args.output, args.training_manifest)
        return
    if not args.root:
        raise ValueError('At least one root is required')
    if args.workers < 1 or args.examples < 1 or args.chunk_bytes < 1:
        raise ValueError('workers and examples must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    files, excluded = discover(args.root)
    write_json(args.output / 'inventory.json', {'roots': list(map(str, args.root)),
                                               'files': files, 'excluded': excluded})
    print(json.dumps({'event': 'inventory', 'files': len(files),
                      'bytes': sum(item['bytes'] for item in files), 'excluded': len(excluded)}), flush=True)
    if args.inventory_only:
        return
    results = []
    if args.resume_from is not None:
        allowed = {item['path'] for item in files}
        for line in (args.resume_from / 'files.jsonl').read_text().splitlines():
            previous = json.loads(line)
            if previous['path'] not in allowed:
                continue
            if any('__container_keys__' in group['first_record']['fields'] for group in previous['groups']):
                continue
            if any(group['format'] == 'request_cases' and
                   {'protocol', 'files', 'records'} <= set(group['first_record']['fields'])
                   for group in previous['groups']):
                continue
            current = Path(previous['path']).stat()
            if (current.st_size, current.st_mtime_ns) != (previous['bytes'], previous['mtime_ns']):
                raise ValueError('Completed audit input changed: ' + previous['path'])
            results.append(previous)
    finished = {result['path'] for result in results}
    chunks = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(audit_file, item): item for item in
                   work_items([item for item in files if item['path'] not in finished], args.examples, args.chunk_bytes)}
        with (args.output / 'files.jsonl').open('w') as stream:
            for result in results:
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            for future in as_completed(pending):
                part = future.result()
                parts = chunks.setdefault(part['path'], [])
                parts.append(part)
                if len(parts) < pending[future]['chunks']:
                    print(json.dumps({'event': 'chunk_complete', 'path': part['path'], 'rows': part['rows'],
                                      'completed': len(parts), 'chunks': pending[future]['chunks']}), flush=True)
                    continue
                result = merge_chunks(parts, args.examples)
                del chunks[part['path']]
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                print(json.dumps({'event': 'file_complete', 'path': result['path'],
                                  'rows': result['rows'], 'completed': len(results), 'files': len(files)}), flush=True)
    counts = Counter()
    formats = Counter()
    issues = Counter()
    for result in results:
        for group in result['groups']:
            counts.update(group['state_status'])
            formats[group['format']] += group['rows']
            if group['format'] != 'native':
                issues.update(group['issues'])
    write_json(args.output / 'summary.json', {'files': len(results), 'rows': sum(item['rows'] for item in results),
                                             'formats': formats, 'state_status': counts, 'issues': issues,
                                             'excluded_files': len(excluded), 'roots': list(map(str, args.root))})


if __name__ == '__main__':
    main()
