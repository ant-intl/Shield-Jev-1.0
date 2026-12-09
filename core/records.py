from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from core.api import compile_request, request_from_compiled


FIELDS = ('state', 'question', 'options', 'target', 'kind')
MODEL_FIELDS = ('state', 'question', 'options', 'kind')
PROTOCOL = 'decision-record-v1'
KINDS = {'choice', 'score', 'noul', 'multi-choice'}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_record(row, *, role=None, location='record'):
    missing = set(FIELDS) - row.keys()
    if missing:
        raise ValueError(f'{location}: 缺少字段 {sorted(missing)}')
    if not isinstance(row['state'], (str, dict, list)):
        raise ValueError(f'{location}: state 必须为文本、对象或数组')
    json.dumps(row['state'], allow_nan=False)
    if not isinstance(row['question'], str) or not row['question'].strip():
        raise ValueError(f'{location}: question 必须为非空文本')
    if row['kind'] not in KINDS:
        raise ValueError(f'{location}: 未知 kind')
    options = row['options']
    if (not isinstance(options, list) or not options
            or any(not isinstance(value, str) or not value.strip() for value in options)
            or len(set(options)) != len(options)):
        raise ValueError(f'{location}: options 必须为有序、非空、互不重复的文本数组')
    if row['kind'] == 'noul' and options != ['no', 'yes']:
        raise ValueError(f'{location}: Noul 候选必须保持 no、yes 顺序')
    from core.abstention import output_size
    target = row['target']
    if (not isinstance(target, list) or len(target) != output_size(row)
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   or not 0 <= value <= 1 for value in target)):
        raise ValueError(f'{location}: target 必须匹配决策空间且为有限数值')
    if row['kind'] == 'multi-choice':
        if any(value not in (0, 1) for value in target):
            raise ValueError(f'{location}: Multi-choice target 必须为独立 0/1 标注')
    elif not math.isclose(sum(target), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f'{location}: 分类 target 总和必须为 1')
    if not isinstance(row.get('metadata', {}), dict):
        raise ValueError(f'{location}: metadata 必须为对象')
    if 'source_id' in row and (not isinstance(row['source_id'], str) or not row['source_id'].strip()):
        raise ValueError(f'{location}: source_id 必须为非空文本')
    if 'domain' in row and row['domain'] is not None and (not isinstance(row['domain'], str) or not row['domain'].strip()):
        raise ValueError(f'{location}: domain 必须为非空文本或 null')
    split = row.get('split', row.get('metadata', {}).get('split'))
    allowed = {'train': {'train', 'training'}, 'calibration': {'calibration'},
               'evaluation': {'validation', 'valid', 'val', 'dev', 'test', 'evaluation', 'ood', 'holdout', 'cross_domain'}}
    if role is not None and not (role == 'evaluation' and split is None) and str(split).lower() not in allowed[role]:
        raise ValueError(f'{location}: {role} 输入的原始划分为 {split!r}')
    return row


def request_definition(row):
    metadata = row.get('metadata', {})
    original, generated = metadata.get('original_request'), metadata.get('inference_request')
    if original is not None and generated is not None and original != generated:
        raise ValueError('原始请求与推理请求定义不一致：' + str(row.get('id')))
    request = original if original is not None else generated
    if request is not None:
        return request['key'], deepcopy(request['definition'])
    if isinstance(row['question'], dict):
        return str(row.get('question_key', 'decision')), deepcopy(row['question'])
    if 'compiled_request_sha256' in row:
        fields = (*MODEL_FIELDS, 'answer_keys', 'legend', 'threshold', 'input_protocol')
        compiled = {field: deepcopy(row[field]) for field in fields if field in row}
        compiled['id'] = str(row.get('question_key', 'decision'))
        return request_from_compiled(compiled)
    from core.decision_protocol import inference_question
    return 'decision', inference_question(row)


def model_record(row):
    key, definition = request_definition(row)
    compiled = compile_request(row['state'], {key: definition})[0]
    if isinstance(row['question'], str) and any(compiled[field] != row[field] for field in MODEL_FIELDS):
        raise ValueError('模型请求改变原始输入：' + str(row.get('id')))
    if any(name in row.get('metadata', {}) for name in ('original_request', 'inference_request')):
        for field in ('answer_keys', 'legend'):
            if field in row and row[field] != compiled.get(field):
                raise ValueError('记录的软件映射与完整请求不一致：' + str(row.get('id')) + '/' + field)
    return compiled


def canonical_record(original, *, source=None, domain=None, split=None, role=None, compiled=None):
    if not isinstance(original, dict):
        raise ValueError('监督记录必须为对象')
    row = dict(original)
    metadata = dict(row.get('metadata') or {})
    row['metadata'] = metadata
    typed = isinstance(row.get('question'), dict)
    bound = any(name in metadata for name in ('original_request', 'inference_request'))
    if not typed and not bound and 'compiled_request_sha256' not in row:
        fields = {field: row.pop(field) for field in ('answer_keys', 'legend', 'label', 'labels', 'question_key')
                  if field in row}
        if fields:
            saved = metadata.get('original_record_fields', {})
            if not isinstance(saved, dict) or any(key in saved and saved[key] != value for key, value in fields.items()):
                raise ValueError('原始记录字段的保存内容不一致：' + str(row.get('id')))
            metadata['original_record_fields'] = {**saved, **fields}
    if typed:
        key = str(row.get('question_key', 'decision'))
        compiled = compiled if compiled is not None else compile_request(row['state'], {key: row['question']})[0]
        for field in ('kind', 'options', 'answer_keys'):
            if field in row and row[field] != compiled[field]:
                raise ValueError(f'{row.get("id")}: 原始 {field} 与题面编译结果冲突')
        request = {'key': compiled['id'], 'definition': deepcopy(row['question'])}
        if 'original_request' in metadata and metadata['original_request'] != request:
            raise ValueError('原始请求记录冲突：' + str(row.get('id')))
        metadata['original_request'] = request
        for field in MODEL_FIELDS:
            row[field] = compiled[field]
        for field in ('answer_keys', 'legend', 'threshold', 'input_protocol'):
            if field in compiled:
                row[field] = compiled[field]
    labels = original.get('label', original.get('labels')) if typed or bound or compiled is not None or 'compiled_request_sha256' in row else None
    if labels is not None:
        if not isinstance(labels, list) or (not labels and row['kind'] != 'multi-choice'):
            raise ValueError('原始标签必须为候选键数组：' + str(row.get('id')))
        keys = (compiled['answer_keys'] if compiled is not None else model_record(row)['answer_keys'])
        aliases = {'yes': 'true', 'no': 'false', '1': 'true', '0': 'false'}
        labels = [aliases.get(str(value).lower(), str(value).lower()) if row['kind'] == 'noul'
                  else str(value) for value in labels]
        if len(set(labels)) != len(labels) or not set(labels) <= set(keys):
            raise ValueError('原始标签与候选键不一致：' + str(row.get('id')))
        expected = [float(key in labels) / (1 if row['kind'] == 'multi-choice' else len(labels)) for key in keys]
        if row.get('target') is None:
            if 'target' in row:
                metadata['original_target'] = None
            else:
                metadata['original_target_missing'] = True
            if row['kind'] != 'multi-choice' and ('target' in original or len(labels) > 1):
                row['supervision'] = {'type': 'acceptable_label_set'}
            row['target'] = expected
        elif len(row['target']) != len(expected) or any(not math.isclose(value, gold, abs_tol=1e-8)
                                                       for value, gold in zip(row['target'], expected)):
            raise ValueError('原始标签与 target 不一致：' + str(row.get('id')))
    if 'split' not in row and 'split' in metadata:
        row['split'] = metadata['split']
    if 'split' not in row and split is not None:
        metadata['original_split_missing'] = True
        row['split'] = split
    row.setdefault('source_id', metadata.get('source_id') or row.get('source') or source)
    row.setdefault('domain', metadata.get('domain', domain))
    row.setdefault('source', row['source_id'])
    if row.get('id') is not None:
        row.setdefault('group_id', metadata.get('group_id') or row['id'])
    if row.get('source_id') is None:
        raise ValueError('缺少原始来源标识：' + str(row.get('id')))
    validate_record(row, role=role, location=str(row.get('id', 'record')))
    if typed or compiled is not None or bound or 'compiled_request_sha256' in row:
        actual = model_record(row)
        if compiled is not None and actual != compiled:
            raise ValueError('完整模型请求在转换后发生变化：' + str(row.get('id')))
    return row


def derived_record(row):
    from core.decision_protocol import inference_question

    row = deepcopy(row)
    metadata = row.setdefault('metadata', {})
    parent = {key: row.pop(key) for key in ('answer_keys', 'legend', 'label', 'labels', 'compiled_request_sha256')
              if key in row}
    if 'original_request' in metadata:
        parent['request'] = metadata.pop('original_request')
    if 'inference_request' in metadata:
        parent['inference_request'] = metadata.pop('inference_request')
    if parent:
        metadata.setdefault('parent_requests', []).append(parent)
    definition = inference_question(row)
    compiled = compile_request(row['state'], {'decision': definition})[0]
    metadata['original_request'] = {'key': 'decision', 'definition': definition}
    for field in ('answer_keys', 'legend', 'threshold', 'input_protocol'):
        if field in compiled:
            row[field] = compiled[field]
    return canonical_record(row, compiled=compiled)


def iter_records(path, *, source=None, split=None, role=None, prepared=False):
    import ijson
    import orjson

    path = Path(path)
    if path.suffix == '.parquet':
        from core.data_process import _read_parquet
        for row in _read_parquet(path):
            yield row if prepared else canonical_record(row, source=source, split=split, role=role)
        return
    if path.suffix not in ('.json', '.jsonl'):
        raise ValueError('正式记录必须为 JSON、JSONL 或 Parquet：' + str(path))
    with path.open('rb') as stream:
        if path.suffix == '.json':
            first = next(ijson.parse(stream), None)
            if first is None or first[1] != 'start_array':
                raise ValueError('正式 JSON 记录必须为数组：' + str(path))
            stream.seek(0)
        rows = ijson.items(stream, 'item', use_float=True) if path.suffix == '.json' else (
            orjson.loads(line) for line in stream if line.strip())
        for row in rows:
            yield row if prepared else canonical_record(row, source=source, split=split, role=role)
