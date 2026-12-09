from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

from core.records import FIELDS, iter_records, validate_record


SPLITS = ('train', 'calibration', 'validation', 'test', 'ood')
READ_SPLITS = SPLITS + ('training', 'dev', 'valid', 'val', 'evaluation', 'holdout', 'unassigned', 'unsplit')
REQUIRED = {'id', 'group_id', 'split', 'source', 'state', 'question', 'kind', 'options', 'target', 'metadata'}
SOURCE_COLUMNS = {'source_id', 'domain'}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def split_group(group_id: str, seed: int = 42, source_train: bool = False) -> str:
    bucket = int(_hash([seed, group_id])[:16], 16) % 10000
    boundaries = ((8000, 'train'), (9000, 'calibration'), (10000, 'validation')) if source_train else (
        (8000, 'train'), (8500, 'calibration'), (9000, 'validation'), (10000, 'test'))
    return next(name for upper, name in boundaries if bucket < upper)


def read_jsonl(path: str | Path) -> Iterable[dict]:
    with Path(path).open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_number}: record must be an object')
            yield row


def _read_parquet(path: Path) -> Iterable[dict]:
    import pyarrow.parquet as parquet

    for row in parquet.read_table(path).to_pylist():
        state = json.loads(row.pop('state_json'))
        metadata = json.loads(row.pop('metadata_json'))
        row.pop('record_json', None)
        row.pop('original_line_number', None)
        row['state'], row['metadata'] = state, metadata
        yield row


def read_split_directory(path: str | Path) -> Iterable[dict]:
    directory = Path(path)
    if not directory.is_dir():
        raise ValueError(f'not a dataset directory: {directory}')
    for split in READ_SPLITS:
        sources = sorted(directory.glob(f'{split}.jsonl'))
        parquet_sources = sorted(directory.glob(f'{split}-*.parquet'))
        if parquet_sources:
            sources = parquet_sources
        for source in sources:
            rows = iter_records(source, source=str(source.parent), split=split)
            for row in rows:
                if row.get('split') != split:
                    raise ValueError(f'{source}: row {row.get("id", "?")} has split {row.get("split")!r}, expected {split!r}')
                yield row


def input_fingerprint(row: dict) -> str:
    return _hash({'state': row['state'], 'question': ' '.join(row['question'].split()),
                  'kind': row['kind'], 'options': sorted(row['options'])})


def validate_records(records: Iterable[dict], *, require_provenance=False) -> dict:
    ids, groups, inputs, context_splits = set(), {}, {}, {}
    counts, kinds, families, sources = Counter(), Counter(), Counter(), Counter()
    for line, row in enumerate(records, 1):
        prefix = f'record {line} ({row.get("id", "?")}): '

        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(prefix + message)

        required = REQUIRED if require_provenance else set(FIELDS) | {'id'}
        require(required <= set(row), f'expected schema fields {sorted(required)}')
        validate_record(row, location=prefix)
        if 'source_id' in row:
            require(isinstance(row['source_id'], str) and bool(row['source_id'].strip()), 'source_id must be a nonempty string')
        if 'domain' in row:
            require(row['domain'] is None or isinstance(row['domain'], str) and bool(row['domain'].strip()), 'domain must be null or a nonempty string')
        require(all(isinstance(row[key], str) and row[key].strip() for key in ('id', 'group_id', 'source', 'question')
                    if key in row and (require_provenance or key in ('id', 'question'))),
                'identifiers, source and question must be nonempty strings')
        require(row['id'] not in ids, 'duplicate id')
        if require_provenance:
            require(row['split'] in SPLITS, 'unknown split')
        target = row['target']
        metadata = row.get('metadata', {})
        require(isinstance(metadata, dict), 'metadata must be an object')
        provenance = metadata.get('provenance', {})
        if require_provenance:
            require(isinstance(provenance, dict) and provenance.get('type') == 'import', 'source import provenance is required')
            require(isinstance(provenance.get('license'), str) and bool(provenance['license']), 'provenance license is required')
            require(bool(provenance.get('split_policy')), 'provenance split_policy is required')
            require(all(provenance.get(key) for key in ('input_sha256', 'source_url', 'original_id')), 'incomplete import provenance')
        if row['kind'] == 'score' and (require_provenance or 'score_values' in metadata):
            values = metadata.get('score_values')
            require(isinstance(values, list) and len(values) == len(target), 'score_values must align with ordered options')
            require(all(type(value) in (int, float) and math.isfinite(value) for value in values), 'score_values must be finite numeric values')
            require(all(left < right for left, right in zip(values, values[1:])), 'score_values must be strictly increasing')
        group, split = row.get('group_id', row['id']), row.get('split', metadata.get('split'))
        require(group not in groups or groups[group] == split, 'group appears in multiple splits')
        context = _hash({'state': row['state'], 'question': ' '.join(row['question'].split()), 'kind': row['kind']})
        require(context not in context_splits or context_splits[context] == split, 'duplicate input appears across splits')
        fingerprint = input_fingerprint(row)
        target_by_label = dict(zip(row['options'], target))
        if fingerprint in inputs:
            previous_split, previous_target = inputs[fingerprint]
            require(previous_split == split, 'duplicate input appears across splits')
            require(previous_target == target_by_label, 'identical input has conflicting targets')
        ids.add(row['id'])
        groups[group], context_splits[context], inputs[fingerprint] = split, split, (split, target_by_label)
        counts[split] += 1
        kinds[row['kind']] += 1
        families[metadata.get('family', 'import')] += 1
        sources[row.get('source_id', row.get('source', '<unspecified>'))] += 1
    if not ids:
        raise ValueError('dataset is empty')
    return {'records': len(ids), 'groups': len(groups), 'unique_inputs': len(inputs),
            'splits': dict(sorted(counts.items(), key=lambda item: str(item[0]))), 'kinds': dict(sorted(kinds.items())),
            'families': dict(sorted(families.items())), 'sources': dict(sorted(sources.items()))}


def _write_dataset(records: list[dict], output_dir: str | Path, configuration: dict) -> dict:
    summary = validate_records(records, require_provenance=True)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    checksums = {}
    for split in SPLITS:
        path = output / f'{split}.jsonl'
        with path.open('w', encoding='utf-8') as handle:
            for row in records:
                if row['split'] == split:
                    handle.write(_json(row) + '\n')
        checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'schema_version': 1, 'configuration': configuration, 'summary': summary,
                'files_sha256': checksums, 'model_input_fields': ['state', 'question', 'kind', 'options']}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return manifest


def import_classification(input_path: str | Path, output_dir: str | Path, *, labels: list[str],
                          question: str, source: str, source_url: str, license_name: str,
                          kind: str = 'choice', text_field: str = 'text', label_field: str = 'label',
                          group_field: str = 'group_id', split_field: str = 'split', seed: int = 42) -> dict:
    if kind not in ('choice', 'multi-choice', 'noul', 'score'):
        raise ValueError('unsupported classification kind')
    if len(labels) < 2 or len(set(labels)) != len(labels) or not all(isinstance(value, str) and value for value in labels):
        raise ValueError('labels must contain at least two distinct nonempty labels')
    if kind == 'noul' and len(labels) != 2:
        raise ValueError('noul requires two source labels in no, yes order')
    if not all(value.strip() for value in (question, source, source_url, license_name)):
        raise ValueError('question, source, source_url and license must be specified')
    path = Path(input_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    options = ['no', 'yes'] if kind == 'noul' else list(labels)
    records = []
    for index, raw in enumerate(read_jsonl(path)):
        if not isinstance(raw.get(text_field), str) or not raw[text_field].strip():
            raise ValueError(f'input row {index + 1}: {text_field} must be nonempty text')
        original_label = raw.get(label_field)
        if kind == 'multi-choice':
            if (not isinstance(original_label, list) or any(not isinstance(value, str) for value in original_label)
                    or len(set(original_label)) != len(original_label) or not set(original_label) <= set(labels)):
                raise ValueError(f'input row {index + 1}: multi-choice labels must be distinct known label names')
            selected = set(original_label)
            label = list(original_label)
        else:
            label = str(original_label)
            if label not in labels:
                raise ValueError(f'input row {index + 1}: unknown label {label!r}')
            selected = {options[labels.index(label)]}
        state = {'text': raw[text_field]}
        group_key = str(raw[group_field]) if raw.get(group_field) is not None else _hash(' '.join(raw[text_field].split()))
        group_id = f'import:{source}:{_hash(group_key)[:24]}'
        declared_split = raw.get(split_field)
        if declared_split is None:
            split = split_group(group_id, seed)
        elif declared_split == 'train':
            split = split_group(group_id, seed, source_train=True)
        elif declared_split in SPLITS:
            split = declared_split
        else:
            raise ValueError(f'input row {index + 1}: unrecognized source split {declared_split!r}')
        row_options = list(options)
        if kind == 'choice':
            random.Random(int(_hash([seed, group_id, index]), 16)).shuffle(row_options)
        provenance = {'type': 'import', 'input_sha256': digest, 'source_url': source_url,
                      'license': license_name, 'original_id': str(raw.get('id', index + 1)),
                      'original_split': declared_split, 'original_label': label,
                      'split_policy': 'preserve_eval_group_sha256_v1', 'seed': seed}
        metadata = {'target_basis': 'source_hard_label', 'provenance': provenance}
        if kind == 'score':
            metadata['score_values'] = list(range(len(options)))
        records.append({'id': f'import:{source}:{digest[:12]}:{index}', 'group_id': group_id,
                        'split': split, 'source': source, 'state': state, 'question': question,
                        'kind': kind, 'options': row_options,
                        'target': [float(option in selected) for option in row_options], 'metadata': metadata})
    return _write_dataset(records, output_dir, {'type': 'import', 'source': source,
                                               'input_sha256': digest, 'labels': labels, 'kind': kind, 'seed': seed})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='读取、校验和导入原始分类数据。')
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate', help='校验 JSONL 或目录中的划分文件')
    validate.add_argument('path', type=Path)
    importer = commands.add_parser('import-jsonl', help='导入分类或逐标签多选原始标注')
    importer.add_argument('--input', required=True, type=Path)
    importer.add_argument('--output-dir', required=True, type=Path)
    importer.add_argument('--labels', required=True, nargs='+')
    importer.add_argument('--question', required=True)
    importer.add_argument('--kind', choices=('choice', 'multi-choice', 'noul', 'score'), default='choice')
    importer.add_argument('--source', required=True)
    importer.add_argument('--source-url', required=True)
    importer.add_argument('--license', required=True, dest='license_name')
    importer.add_argument('--text-field', default='text')
    importer.add_argument('--label-field', default='label')
    importer.add_argument('--group-field', default='group_id')
    importer.add_argument('--split-field', default='split')
    importer.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.command == 'validate':
        records = read_split_directory(args.path) if args.path.is_dir() else read_jsonl(args.path)
        result = validate_records(records)
    else:
        values = vars(args).copy()
        values.pop('command')
        values['input_path'] = values.pop('input')
        result = import_classification(**values)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
