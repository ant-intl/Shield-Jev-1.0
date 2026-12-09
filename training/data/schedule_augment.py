from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from itertools import islice
import json
import math
from pathlib import Path
from random import Random
import sys

from core.records import canonical_record, derived_record

from training.data.audit_structure import has_content
from training.data.materials import canonical_text
from training.data.mixture.files import checked_identity, publication, write_rows
from training.data.model_inputs import encoded_lengths
from training.data.storage import file_identity, merged_data_directory, read_json, write_json
from training.layout import resolve_local_nas_path


@lru_cache(maxsize=2)
def _tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=True)


def _measure_batch(rows, model, limit):
    tokenizer = _tokenizer(model)
    result = [encoded_lengths(tokenizer, row) for row in rows]
    for row, (longest, _) in zip(rows, result, strict=True):
        if not 0 < longest <= limit:
            raise ValueError('完整候选输入超过模型窗口：' + row['id'])
    return result


PROTOCOLS = {
    'polarity-flip': 'polarity-flip-v1',
    'verbalizer-variants': 'verbalizer-variants-v1',
    'option-subset': 'option-subset-v1',
    'material-distractor': 'material-distractor-v1',
    'hard-error-replay': 'hard-error-replay-v1',
    'decompose-multichoice': 'decompose-multichoice-v1',
    'robustness-transform': 'robustness-transform-v1',
}

ROBUSTNESS_TRANSFORM_NAMES = frozenset({
    'state-reformat',
    'criteria-verbosity',
    'ocr-noise',
    'misleading-injection',
})

DISTRACTOR_WRAPPERS = frozenset({'labeled', 'plain', 'neutral_headers'})
_NEUTRAL_HEADERS = (
    '',
    '--- Additional Context ---\n',
    'Background Record:\n',
    'Reference Excerpt:\n',
)


def _row_rng(seed, method, row_id):
    return Random(json.dumps([seed, method, str(row_id)], ensure_ascii=False))


def _resolve_manifest_path(base_dir, raw):
    path = Path(raw)
    return resolve_local_nas_path(path) if path.is_absolute() else (base_dir / path).resolve()


def _resolve_path_list(base_dir, raw, field_name):
    if isinstance(raw, str) and raw.strip():
        items = [raw]
    elif isinstance(raw, list) and raw and all(isinstance(x, str) and x.strip() for x in raw):
        items = raw
    else:
        raise ValueError(f'{field_name} 必须为非空路径字符串或路径列表')
    return tuple(str(_resolve_manifest_path(base_dir, item)) for item in items)


def _parse_source_filter(raw, field_name):
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or any(not isinstance(x, str) or not x.strip() for x in raw):
        raise ValueError(f'{field_name} 必须为非空来源名数组')
    return tuple(dict.fromkeys(raw))


def load_config(method, path):
    path = Path(path).resolve(strict=True)
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f'{method} 配方必须为 JSON 对象')
    if method not in PROTOCOLS or config.get('protocol') != PROTOCOLS[method]:
        raise ValueError(f'{method} 配方 protocol 必须为 {PROTOCOLS.get(method)}')
    base = _resolve_manifest_path(path.parent, config['base_manifest'])
    output = _resolve_manifest_path(path.parent, config['output'])
    model = str(config['model'])
    seed = config['seed']
    max_length = config['max_length']
    if type(seed) is not int or type(max_length) is not int or max_length < 1 or not model.strip():
        raise ValueError('seed、max_length 或 model 配置无效')
    result = {
        'method': method,
        'protocol': config['protocol'],
        'recipe_path': str(path),
        'base_manifest': str(base),
        'output': str(output),
        'model': model,
        'seed': seed,
        'max_length': max_length,
        'arm': str(config.get('arm') or method),
    }
    if method == 'polarity-flip':
        rate = config.get('flip_rate', 0.5)
        mode = config.get('mode', 'replace')
        if not isinstance(rate, (int, float)) or not 0 < float(rate) <= 1:
            raise ValueError('polarity-flip 的 flip_rate 必须在 (0, 1] 内')
        if mode not in ('replace', 'paired'):
            raise ValueError('polarity-flip 的 mode 必须为 replace 或 paired')
        result['flip_rate'] = float(rate)
        result['mode'] = mode
        result['approvals'] = str(_resolve_manifest_path(path.parent, config['approvals']))
    elif method == 'verbalizer-variants':
        rate = config.get('apply_rate', 1.0)
        if not isinstance(rate, (int, float)) or not 0 < float(rate) <= 1:
            raise ValueError('verbalizer-variants 的 apply_rate 必须在 (0, 1] 内')
        result['apply_rate'] = float(rate)
        result['approvals'] = str(_resolve_manifest_path(path.parent, config['approvals']))
    elif method == 'option-subset':
        min_options = config.get('min_options', 6)
        keep_min = config.get('keep_min', 4)
        keep_max = config.get('keep_max', 6)
        rate = config.get('apply_rate', 1.0)
        sampling = config.get('sampling', 'random')
        if (any(type(v) is not int or v < 2 for v in (min_options, keep_min, keep_max))
                or keep_min > keep_max or keep_min > min_options
                or not isinstance(rate, (int, float)) or not 0 < float(rate) <= 1
                or sampling not in ('random', 'hard_negative')):
            raise ValueError('option-subset 的候选数区间、apply_rate 或 sampling 无效')
        result.update(min_options=min_options, keep_min=keep_min, keep_max=keep_max,
                      apply_rate=float(rate), sampling=sampling)
        if sampling == 'hard_negative':
            hard_ratio = config.get('hard_negative_ratio', 0.75)
            if not isinstance(hard_ratio, (int, float)) or not 0 < float(hard_ratio) <= 1:
                raise ValueError('option-subset 的 hard_negative_ratio 必须在 (0, 1] 内')
            if 'annotations' not in config:
                raise ValueError('option-subset 的 hard_negative 模式需要 annotations 打分文件')
            result['annotations'] = _resolve_path_list(path.parent, config['annotations'], 'annotations')
            result['hard_negative_ratio'] = float(hard_ratio)
    elif method == 'material-distractor':
        rate = config.get('apply_rate', 0.5)
        max_chars = config.get('max_distractor_chars', 600)
        wrapper = config.get('wrapper', 'labeled')
        if (not isinstance(rate, (int, float)) or not 0 < float(rate) <= 1
                or type(max_chars) is not int or max_chars < 32
                or wrapper not in DISTRACTOR_WRAPPERS):
            raise ValueError('material-distractor 的 apply_rate、max_distractor_chars 或 wrapper 无效')
        result.update(
            apply_rate=float(rate),
            max_distractor_chars=max_chars,
            wrapper=wrapper,
            include_sources=_parse_source_filter(config.get('include_sources'), 'include_sources'),
            exclude_sources=_parse_source_filter(config.get('exclude_sources'), 'exclude_sources'),
        )
    elif method == 'hard-error-replay':
        if 'annotations' not in config:
            raise ValueError('hard-error-replay 需要 annotations 打分文件')
        replay_ratio = config.get('replay_ratio', 0.15)
        min_wrong_prob = config.get('min_wrong_prob', 0.7)
        min_brier = config.get('min_brier', 0.5)
        max_nll = config.get('max_nll', 6.0)
        max_replays = config.get('max_replays_per_row', 2)
        easy_min_gold = config.get('easy_min_gold_prob', 0.85)
        shuffle_options = config.get('shuffle_options', True)
        verify_min_gold = config.get('verify_min_gold_prob', 0.4)
        if (not isinstance(replay_ratio, (int, float)) or not 0 < float(replay_ratio) <= 0.5
                or not isinstance(min_wrong_prob, (int, float)) or not 0 < float(min_wrong_prob) < 1
                or not isinstance(min_brier, (int, float)) or not 0 <= float(min_brier) <= 2
                or (max_nll is not None and (not isinstance(max_nll, (int, float)) or float(max_nll) <= 0))
                or type(max_replays) is not int or max_replays < 1
                or not isinstance(easy_min_gold, (int, float)) or not 0 < float(easy_min_gold) <= 1
                or type(shuffle_options) is not bool
                or not isinstance(verify_min_gold, (int, float)) or not 0 < float(verify_min_gold) <= 1):
            raise ValueError('hard-error-replay 阈值或回放比例配置无效')
        result.update(
            annotations=_resolve_path_list(path.parent, config['annotations'], 'annotations'),
            replay_ratio=float(replay_ratio),
            min_wrong_prob=float(min_wrong_prob),
            min_brier=float(min_brier),
            max_nll=None if max_nll is None else float(max_nll),
            max_replays_per_row=max_replays,
            easy_min_gold_prob=float(easy_min_gold),
            shuffle_options=shuffle_options,
            verify_min_gold_prob=float(verify_min_gold),
        )
        if config.get('verify_annotations') is not None:
            result['verify_annotations'] = _resolve_path_list(
                path.parent, config['verify_annotations'], 'verify_annotations'
            )
        if config.get('question_approvals') is not None:
            result['question_approvals'] = str(_resolve_manifest_path(path.parent, config['question_approvals']))
        if config.get('verbalizer_approvals') is not None:
            result['verbalizer_approvals'] = str(_resolve_manifest_path(path.parent, config['verbalizer_approvals']))
        if config.get('polarity_approvals') is not None:
            result['polarity_approvals'] = str(_resolve_manifest_path(path.parent, config['polarity_approvals']))
    elif method == 'decompose-multichoice':
        rate = config.get('apply_rate', 1.0)
        neg_pos_ratio = config.get('neg_pos_ratio', 1.0)
        zero_pos_neg = config.get('zero_positive_negatives', 1)
        max_items = config.get('max_items_per_row', 8)
        keep_orig = config.get('keep_original_ratio', 0.5)
        replace_budget = config.get('replace_budget_ratio')
        if (not isinstance(rate, (int, float)) or not 0 < float(rate) <= 1
                or not isinstance(neg_pos_ratio, (int, float)) or float(neg_pos_ratio) < 0
                or type(zero_pos_neg) is not int or zero_pos_neg < 0
                or type(max_items) is not int or max_items < 1
                or not isinstance(keep_orig, (int, float)) or not 0 <= float(keep_orig) <= 1
                or (replace_budget is not None
                    and (not isinstance(replace_budget, (int, float)) or not 0 < float(replace_budget) <= 0.5))):
            raise ValueError('decompose-multichoice 参数配置无效')
        if float(keep_orig) == 1.0 and replace_budget is None:
            raise ValueError('decompose-multichoice 在 keep_original_ratio=1.0 时必须指定 replace_budget_ratio')
        result.update(
            approvals=str(_resolve_manifest_path(path.parent, config['approvals'])),
            apply_rate=float(rate),
            neg_pos_ratio=float(neg_pos_ratio),
            zero_positive_negatives=zero_pos_neg,
            max_items_per_row=max_items,
            keep_original_ratio=float(keep_orig),
            replace_budget_ratio=None if replace_budget is None else float(replace_budget),
        )
    elif method == 'robustness-transform':
        transform = config.get('transform')
        rate = config.get('apply_rate', 0.5)
        transform_cfg = config.get('transform_config') or {}
        if (not isinstance(transform, str) or transform not in ROBUSTNESS_TRANSFORM_NAMES
                or not isinstance(rate, (int, float)) or not 0 < float(rate) <= 1
                or not isinstance(transform_cfg, dict)):
            raise ValueError('robustness-transform 的 transform、apply_rate 或 transform_config 无效')
        result.update(
            transform=transform,
            apply_rate=float(rate),
            transform_config=transform_cfg,
            include_sources=_parse_source_filter(config.get('include_sources'), 'include_sources'),
            exclude_sources=_parse_source_filter(config.get('exclude_sources'), 'exclude_sources'),
        )
    else:
        raise ValueError('未知调度增强方法：' + method)
    return result


def _load_polarity_approvals(path):
    raw = read_json(path)
    entries = raw.get('mappings') if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('polarity-flip 审批清单缺少 mappings 数组')
    mapping = {}
    for item in entries:
        if not isinstance(item, dict) or any(
                not isinstance(item.get(k), str) or not item[k].strip()
                for k in ('source_id', 'question', 'flipped_question', 'reviewed_by', 'review_reference')):
            raise ValueError('polarity-flip 审批条目缺少必要字段')
        key = (item['source_id'], item['question'])
        if key in mapping:
            raise ValueError('polarity-flip 审批清单存在重复题面：' + item['source_id'])
        if canonical_text(item['question']) == canonical_text(item['flipped_question']):
            raise ValueError('polarity-flip 反转题面与原题面相同：' + item['source_id'])
        mapping[key] = item['flipped_question']
    return mapping


def _load_verbalizer_approvals(path):
    raw = read_json(path)
    entries = raw.get('mappings') if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('verbalizer-variants 审批清单缺少 mappings 数组')
    mapping = {}
    for item in entries:
        source_id = item.get('source_id')
        original = item.get('options')
        variants = item.get('variants')
        if (not isinstance(source_id, str) or not source_id.strip()
                or not isinstance(original, list) or len(original) < 2
                or any(not isinstance(o, str) or not o.strip() for o in original)
                or len(set(original)) != len(original)
                or not isinstance(variants, list) or not variants):
            raise ValueError('verbalizer-variants 审批条目格式无效')
        key = (source_id, tuple(original))
        if key in mapping:
            raise ValueError('verbalizer-variants 审批清单存在重复选项组：' + source_id)
        parsed = []
        seen = {tuple(canonical_text(o) for o in original)}
        for entry in variants:
            opts = entry.get('options') if isinstance(entry, dict) else None
            if (not isinstance(opts, list) or len(opts) != len(original)
                    or any(not isinstance(o, str) or not o.strip() for o in opts)
                    or len(set(opts)) != len(opts)
                    or any(not isinstance(entry.get(k), str) or not entry[k].strip()
                           for k in ('reviewed_by', 'review_reference'))):
                raise ValueError('verbalizer-variants 变体条目格式或审批记录无效：' + source_id)
            norm = tuple(canonical_text(o) for o in opts)
            if norm in seen:
                raise ValueError('verbalizer-variants 变体与原选项或同池重复：' + source_id)
            seen.add(norm)
            parsed.append(tuple(opts))
        mapping[key] = tuple(parsed)
    return mapping


def _load_question_approvals(path):
    raw = read_json(path)
    entries = raw.get('templates') if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('question_approvals 清单缺少 templates 数组')
    mapping = {}
    for item in entries:
        source_id = item.get('source_id') if isinstance(item, dict) else None
        question = item.get('question') if isinstance(item, dict) else None
        train = item.get('train') if isinstance(item, dict) else None
        if (not isinstance(source_id, str) or not source_id.strip()
                or not isinstance(question, str) or not question.strip()
                or not isinstance(train, list) or not train):
            raise ValueError('question_approvals 条目格式无效')
        key = (source_id, question)
        if key in mapping:
            raise ValueError('question_approvals 存在重复题面：' + source_id)
        texts = []
        seen = {canonical_text(question)}
        for entry in train:
            if not isinstance(entry, dict) or any(
                    not isinstance(entry.get(k), str) or not entry[k].strip()
                    for k in ('text', 'reviewed_by', 'review_reference')):
                raise ValueError('question_approvals 变体缺少正文或审批记录：' + source_id)
            norm = canonical_text(entry['text'])
            if norm in seen:
                raise ValueError('question_approvals 变体与原题面或同池重复：' + source_id)
            seen.add(norm)
            texts.append(entry['text'])
        mapping[key] = tuple(texts)
    return mapping


def _load_decompose_approvals(path):
    raw = read_json(path)
    entries = raw.get('mappings') if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('decompose-multichoice 审批清单缺少 mappings 数组')
    mapping = {}
    for item in entries:
        if not isinstance(item, dict) or any(
                not isinstance(item.get(k), str) or not item[k].strip()
                for k in ('source_id', 'question', 'noul_template', 'reviewed_by', 'review_reference')):
            raise ValueError('decompose-multichoice 审批条目缺少必要字段')
        if '{option}' not in item['noul_template']:
            raise ValueError('decompose-multichoice 的 noul_template 必须包含 {option} 占位符：' + item['source_id'])
        key = (item['source_id'], item['question'])
        if key in mapping:
            raise ValueError('decompose-multichoice 审批清单存在重复题面：' + item['source_id'])
        mapping[key] = item['noul_template']
    return mapping


def _parse_annotation_record(item):
    if not isinstance(item, dict) or item.get('id') is None:
        return None
    probs = item.get('probabilities')
    if (not isinstance(probs, list) or not probs
            or any(type(p) not in (int, float) or not math.isfinite(p) for p in probs)):
        return None
    probs = [float(p) for p in probs]
    entry = {'probabilities': probs}
    target = item.get('target')
    if (isinstance(target, list) and len(target) == len(probs)
            and all(type(t) in (int, float) and math.isfinite(t) for t in target)):
        entry['target'] = [float(t) for t in target]
        if max(target) == 1 and sum(target) == 1:
            gold_index = target.index(1)
            gold_prob = probs[gold_index]
            wrong_prob = max((probs[i] for i in range(len(probs)) if i != gold_index), default=0.0)
            brier = sum((p - t) ** 2 for p, t in zip(probs, target))
            raw_nll = item.get('nll')
            nll = (float(raw_nll) if type(raw_nll) in (int, float) and math.isfinite(raw_nll)
                   else -math.log(max(gold_prob, 1e-12)))
            raw_correct = item.get('correct')
            if isinstance(raw_correct, bool):
                correct = raw_correct
            else:
                best_idx = max(range(len(probs)), key=lambda i: probs[i])
                correct = best_idx == gold_index
            entry.update(
                gold_index=gold_index,
                gold_probability=gold_prob,
                wrong_prob=wrong_prob,
                brier=brier,
                nll=nll,
                correct=correct,
            )
    return entry


def _load_annotations(paths):
    scores = {}
    for raw_path in paths:
        path = Path(raw_path).resolve(strict=True)
        with path.open('rb') as stream:
            for line in stream:
                if not line.strip():
                    continue
                item = json.loads(line)
                parsed = _parse_annotation_record(item)
                if parsed is None:
                    continue
                row_id = str(item['id'])
                scores[row_id] = parsed
                if '::' in row_id:
                    stripped = row_id.split('::', 1)[1]
                    scores.setdefault(stripped, parsed)
    return scores


def _score_against_row(row, raw_score):
    if raw_score is None:
        return None
    probs = raw_score['probabilities']
    target = row['target']
    if len(probs) != len(row['options']) or len(probs) != len(target):
        return None
    if max(target) != 1 or sum(target) != 1:
        return None
    gold_index = target.index(1)
    if 'gold_index' in raw_score and raw_score['gold_index'] == gold_index:
        return raw_score
    gold_prob = probs[gold_index]
    wrong_prob = max((probs[i] for i in range(len(probs)) if i != gold_index), default=0.0)
    brier = sum((p - t) ** 2 for p, t in zip(probs, target))
    nll = -math.log(max(gold_prob, 1e-12))
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    return {
        'probabilities': probs,
        'target': [float(t) for t in target],
        'gold_index': gold_index,
        'gold_probability': gold_prob,
        'wrong_prob': wrong_prob,
        'brier': brier,
        'nll': nll,
        'correct': best_idx == gold_index,
    }


def _build_confusion_matrix(rows, scores):
    totals = {}
    counts = Counter()
    for row in rows:
        if row['kind'] != 'choice':
            continue
        scored = _score_against_row(row, scores.get(row['id']))
        if scored is None:
            continue
        key = (row['source_id'], tuple(row['options']), scored['gold_index'])
        probs = scored['probabilities']
        if key not in totals:
            totals[key] = [0.0] * len(probs)
        acc = totals[key]
        for idx, value in enumerate(probs):
            acc[idx] += value
        counts[key] += 1
    return {key: [value / counts[key] for value in acc] for key, acc in totals.items()}


def _non_identity_permutation(length, rng):
    if length < 2:
        return list(range(length))
    if length == 2:
        return [1, 0]
    identity = list(range(length))
    perm = list(identity)
    while perm == identity:
        rng.shuffle(perm)
    return perm


def _load_base_rows(base_manifest_path):
    base_path = Path(base_manifest_path).resolve(strict=True)
    manifest = read_json(base_path)
    train_specs = manifest.get('train')
    order_spec = manifest.get('train_order')
    if not isinstance(train_specs, list) or not train_specs or not isinstance(order_spec, dict):
        raise ValueError('基础清单缺少 train 或 train_order')
    rows = []
    input_paths = [str(base_path)]
    for spec in train_specs:
        path = _resolve_manifest_path(base_path.parent, spec['path'])
        checked_identity(path, spec)
        input_paths.append(str(path))
        with path.open('rb') as stream:
            for line in stream:
                if line.strip():
                    rows.append(canonical_record(json.loads(line), role='train'))
    order_path = _resolve_manifest_path(base_path.parent, order_spec['path'])
    checked_identity(order_path, order_spec)
    input_paths.append(str(order_path))
    order = read_json(order_path)
    if not isinstance(order, list) or len(order) != order_spec['rows']:
        raise ValueError('基础清单的 train_order 长度不符')
    if any(type(idx) is not int or not 0 <= idx < len(rows) for idx in order):
        raise ValueError('基础清单的 train_order 存在越界索引')
    return manifest, rows, order, input_paths


def _excerpt_text(state, max_chars):
    if isinstance(state, str):
        text = state.strip()
    else:
        text = json.dumps(state, ensure_ascii=False, separators=(', ', ': '))
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(' ', 1)[0]
    return (cut if len(cut) >= max_chars // 2 else text[:max_chars]).rstrip() + ' ...'


def _inject_str_distractor(state, snippet, pos, wrapper='labeled', rng=None):
    if wrapper == 'plain':
        block = snippet
    elif wrapper == 'neutral_headers':
        header = _NEUTRAL_HEADERS[rng.randrange(len(_NEUTRAL_HEADERS))] if rng is not None else ''
        block = header + snippet
    else:
        block = '[Unrelated background excerpt]\n' + snippet
    if pos == 'before' or len(state) < 40:
        return block + '\n\n' + state
    if pos == 'after':
        return state + '\n\n' + block
    mid = len(state) // 2
    for sep in ('\n\n', '\n', '. '):
        right = state.find(sep, mid)
        left = state.rfind(sep, 0, mid)
        candidates = [idx for idx in (left, right) if 0 < idx < len(state) - len(sep)]
        if candidates:
            split = min(candidates, key=lambda idx: abs(idx - mid)) + len(sep)
            return state[:split].rstrip() + '\n\n' + block + '\n\n' + state[split:].lstrip()
    return block + '\n\n' + state


def _inject_dict_distractor(state, snippet, pos, wrapper='labeled'):
    if wrapper == 'plain':
        key = 'additional_record_excerpt'
    elif wrapper == 'neutral_headers':
        key = 'background_record_excerpt'
    else:
        key = 'unrelated_background_excerpt'
    while key in state:
        key += '_extra'
    if pos == 'before':
        return {key: snippet, **state}
    return {**state, key: snippet}


def _transform_rows(config, rows, order):
    method = config['method']
    seed = config['seed']
    transformed = 0
    by_source = Counter()
    eligible_by_source = Counter()

    if method == 'polarity-flip':
        mapping = _load_polarity_approvals(config['approvals'])
        rate = config['flip_rate']
        mode = config['mode']
        if mode == 'replace':
            out = []
            for row in rows:
                key = (row['source_id'], row['question'])
                if (row['kind'] == 'noul' and row['options'] == ['no', 'yes']
                        and len(row['target']) == 2 and key in mapping):
                    eligible_by_source[row['source_id']] += 1
                    if _row_rng(seed, method, row['id']).random() < rate:
                        updated = deepcopy(row)
                        updated['question'] = mapping[key]
                        updated['target'] = [row['target'][1], row['target'][0]]
                        updated.setdefault('metadata', {})['augmentation'] = {
                            'method': method,
                            'mode': mode,
                            'parent_id': row['id'],
                            'flipped': True,
                        }
                        out.append(derived_record(updated))
                        transformed += 1
                        by_source[row['source_id']] += 1
                        continue
                out.append(row)
            return out, None, {
                'mode': mode,
                'transformed_rows': transformed,
                'unchanged_rows': len(rows) - transformed,
                'eligible_by_source': dict(sorted(eligible_by_source.items())),
                'transformed_by_source': dict(sorted(by_source.items())),
            }

        # mode == 'paired': keep original rows intact, append flipped twins, and place [orig, flip]
        # consecutively in new_order while preserving per-source counts and exact schedule length.
        eligible_positions_by_source = defaultdict(list)
        for pos, row_idx in enumerate(order):
            row = rows[row_idx]
            key = (row['source_id'], row['question'])
            if (row['kind'] == 'noul' and row['options'] == ['no', 'yes']
                    and len(row['target']) == 2 and key in mapping):
                eligible_positions_by_source[row['source_id']].append(pos)
                eligible_by_source[row['source_id']] += 1

        paired_positions = set()
        dropped_positions = set()
        for src, positions in sorted(eligible_positions_by_source.items()):
            pair_count = min(round(len(positions) * rate), len(positions) // 2)
            if pair_count <= 0:
                continue
            rng = _row_rng(seed, f'{method}:paired', src)
            shuffled = list(positions)
            rng.shuffle(shuffled)
            paired_positions.update(shuffled[:pair_count])
            dropped_positions.update(shuffled[pair_count:2 * pair_count])
            by_source[src] += pair_count

        out = list(rows)
        flip_index_by_orig = {}
        new_order = []
        for pos, row_idx in enumerate(order):
            if pos in dropped_positions:
                continue
            new_order.append(row_idx)
            if pos in paired_positions:
                if row_idx not in flip_index_by_orig:
                    row = rows[row_idx]
                    key = (row['source_id'], row['question'])
                    updated = deepcopy(row)
                    updated['id'] = f"{row['id']}__aug/{method}"
                    updated['group_id'] = row.get('group_id', row['id'])
                    updated['question'] = mapping[key]
                    updated['target'] = [row['target'][1], row['target'][0]]
                    updated.setdefault('metadata', {})['augmentation'] = {
                        'method': method,
                        'mode': mode,
                        'parent_id': row['id'],
                        'flipped': True,
                    }
                    flip_index_by_orig[row_idx] = len(out)
                    out.append(derived_record(updated))
                new_order.append(flip_index_by_orig[row_idx])
                transformed += 1
        return out, new_order, {
            'mode': mode,
            'transformed_rows': len(flip_index_by_orig),
            'paired_slots': transformed,
            'unchanged_rows': len(rows),
            'eligible_by_source': dict(sorted(eligible_by_source.items())),
            'transformed_by_source': dict(sorted(by_source.items())),
        }

    if method == 'verbalizer-variants':
        mapping = _load_verbalizer_approvals(config['approvals'])
        rate = config['apply_rate']
        out = []
        for row in rows:
            key = (row['source_id'], tuple(row['options']))
            if row['kind'] == 'choice' and key in mapping:
                eligible_by_source[row['source_id']] += 1
                rng = _row_rng(seed, method, row['id'])
                if rng.random() < rate:
                    variants = mapping[key]
                    chosen = list(variants[rng.randrange(len(variants))])
                    updated = deepcopy(row)
                    updated['options'] = chosen
                    updated.setdefault('metadata', {})['augmentation'] = {
                        'method': method,
                        'parent_id': row['id'],
                        'original_options': list(row['options']),
                    }
                    out.append(derived_record(updated))
                    transformed += 1
                    by_source[row['source_id']] += 1
                    continue
            out.append(row)
        return out, None, {
            'transformed_rows': transformed,
            'unchanged_rows': len(rows) - transformed,
            'eligible_by_source': dict(sorted(eligible_by_source.items())),
            'transformed_by_source': dict(sorted(by_source.items())),
        }

    if method == 'option-subset':
        min_options = config['min_options']
        keep_min = config['keep_min']
        keep_max = config['keep_max']
        rate = config['apply_rate']
        sampling = config['sampling']
        scores = _load_annotations(config['annotations']) if sampling == 'hard_negative' else {}
        confusion = _build_confusion_matrix(rows, scores) if sampling == 'hard_negative' else {}
        hard_ratio = config.get('hard_negative_ratio', 0.75)
        strategy_counts = Counter()
        out = []
        for row in rows:
            opts = row['options']
            target = row['target']
            if (row['kind'] == 'choice' and len(opts) >= min_options
                    and max(target) == 1 and sum(target) == 1):
                eligible_by_source[row['source_id']] += 1
                rng = _row_rng(seed, method, row['id'])
                if rng.random() < rate:
                    gold_index = target.index(1)
                    wrong = [idx for idx in range(len(opts)) if idx != gold_index]
                    k = rng.randint(keep_min, min(keep_max, len(opts)))
                    n_neg = k - 1
                    hard_picked = []
                    if sampling == 'hard_negative':
                        scored = _score_against_row(row, scores.get(row['id']))
                        if scored is not None:
                            neg_scores = scored['probabilities']
                            strategy = 'per_row_hard'
                        else:
                            conf_key = (row['source_id'], tuple(opts), gold_index)
                            neg_scores = confusion.get(conf_key)
                            strategy = 'confusion_matrix_hard' if neg_scores is not None else 'random_fallback'
                        if neg_scores is not None:
                            n_hard = n_neg if hard_ratio >= 1.0 else max(1, min(n_neg, round(n_neg * hard_ratio)))
                            tie_breakers = {idx: rng.random() for idx in wrong}
                            ranked = sorted(wrong, key=lambda idx: (neg_scores[idx], tie_breakers[idx]), reverse=True)
                            hard_picked = ranked[:n_hard]
                            remainder = ranked[n_hard:]
                            rand_picked = rng.sample(remainder, n_neg - n_hard) if n_neg > n_hard else []
                            kept = sorted([gold_index, *hard_picked, *rand_picked])
                        else:
                            kept = sorted([gold_index, *rng.sample(wrong, n_neg)])
                    else:
                        strategy = 'random'
                        kept = sorted([gold_index, *rng.sample(wrong, n_neg)])
                    strategy_counts[strategy] += 1
                    updated = deepcopy(row)
                    updated['options'] = [opts[idx] for idx in kept]
                    updated['target'] = [target[idx] for idx in kept]
                    aug_meta = {
                        'method': method,
                        'sampling': sampling,
                        'sampling_strategy': strategy,
                        'parent_id': row['id'],
                        'original_option_count': len(opts),
                        'kept_indices': kept,
                    }
                    if hard_picked:
                        aug_meta['hard_negative_indices'] = sorted(hard_picked)
                    updated.setdefault('metadata', {})['augmentation'] = aug_meta
                    out.append(derived_record(updated))
                    transformed += 1
                    by_source[row['source_id']] += 1
                    continue
            out.append(row)
        return out, None, {
            'sampling': sampling,
            'sampling_strategy_counts': dict(sorted(strategy_counts.items())),
            'transformed_rows': transformed,
            'unchanged_rows': len(rows) - transformed,
            'eligible_by_source': dict(sorted(eligible_by_source.items())),
            'transformed_by_source': dict(sorted(by_source.items())),
        }

    if method == 'material-distractor':
        rate = config['apply_rate']
        max_chars = config['max_distractor_chars']
        wrapper = config['wrapper']
        include_sources = set(config['include_sources']) if config.get('include_sources') else None
        exclude_sources = set(config['exclude_sources']) if config.get('exclude_sources') else set()
        skipped_by_filter = Counter()
        pool = defaultdict(list)
        for row in rows:
            state = row['state']
            if has_content(state) and isinstance(state, (str, dict)):
                pool[(row['source_id'], type(state).__name__)].append(
                    (row.get('group_id', row['id']), row['id'], _excerpt_text(state, max_chars))
                )
        out = []
        for row in rows:
            src = row['source_id']
            if (include_sources is not None and src not in include_sources) or src in exclude_sources:
                skipped_by_filter[src] += 1
                out.append(row)
                continue
            state = row['state']
            if has_content(state) and isinstance(state, (str, dict)):
                candidates = pool[(src, type(state).__name__)]
                group = row.get('group_id', row['id'])
                distinct = [item for item in candidates if item[0] != group and item[1] != row['id']]
                if distinct:
                    eligible_by_source[src] += 1
                    rng = _row_rng(seed, method, row['id'])
                    if rng.random() < rate:
                        donor_group, donor_id, snippet = distinct[rng.randrange(len(distinct))]
                        updated = deepcopy(row)
                        if isinstance(state, str):
                            pos = rng.choice(('before', 'middle', 'after'))
                            updated['state'] = _inject_str_distractor(state, snippet, pos, wrapper=wrapper, rng=rng)
                        else:
                            pos = rng.choice(('before', 'after'))
                            updated['state'] = _inject_dict_distractor(state, snippet, pos, wrapper=wrapper)
                        updated.setdefault('metadata', {})['augmentation'] = {
                            'method': method,
                            'wrapper': wrapper,
                            'parent_id': row['id'],
                            'donor_id': donor_id,
                            'donor_group_id': donor_group,
                            'position': pos,
                        }
                        out.append(derived_record(updated))
                        transformed += 1
                        by_source[src] += 1
                        continue
            out.append(row)
        return out, None, {
            'wrapper': wrapper,
            'transformed_rows': transformed,
            'unchanged_rows': len(rows) - transformed,
            'eligible_by_source': dict(sorted(eligible_by_source.items())),
            'transformed_by_source': dict(sorted(by_source.items())),
            'skipped_by_filter': dict(sorted(skipped_by_filter.items())),
        }

    if method == 'hard-error-replay':
        primary_scores = _load_annotations(config['annotations'])
        verify_scores = (
            _load_annotations(config['verify_annotations']) if config.get('verify_annotations') else None
        )
        question_map = (
            _load_question_approvals(config['question_approvals']) if config.get('question_approvals') else {}
        )
        verbalizer_map = (
            _load_verbalizer_approvals(config['verbalizer_approvals']) if config.get('verbalizer_approvals') else {}
        )
        polarity_map = (
            _load_polarity_approvals(config['polarity_approvals']) if config.get('polarity_approvals') else {}
        )
        min_wrong_prob = config['min_wrong_prob']
        min_brier = config['min_brier']
        max_nll = config['max_nll']
        replay_ratio = config['replay_ratio']
        max_replays = config['max_replays_per_row']
        easy_min_gold = config['easy_min_gold_prob']
        shuffle_options = config['shuffle_options']
        verify_min_gold = config['verify_min_gold_prob']

        active_row_indices = sorted(set(order))
        scored_rows = {}
        eligible = []
        filtered_by_max_nll = 0
        filtered_by_verifier = 0
        for row_idx in active_row_indices:
            row = rows[row_idx]
            scored = _score_against_row(row, primary_scores.get(row['id']))
            if scored is None:
                continue
            scored_rows[row_idx] = scored
            if scored['correct']:
                continue
            if scored['wrong_prob'] < min_wrong_prob or scored['brier'] < min_brier:
                continue
            if max_nll is not None and scored['nll'] > max_nll:
                filtered_by_max_nll += 1
                continue
            if verify_scores is not None:
                verified = _score_against_row(row, verify_scores.get(row['id']))
                if verified is None or (not verified['correct'] and verified['gold_probability'] < verify_min_gold):
                    filtered_by_verifier += 1
                    continue
            eligible_by_source[row['source_id']] += 1
            eligible.append((scored['brier'], scored['wrong_prob'], row_idx))

        if not eligible:
            raise ValueError('hard-error-replay 未筛出任何符合条件的高置信错题，请检查打分文件或阈值')

        eligible.sort(key=lambda item: (-item[0], -item[1], item[2]))
        hard_error_set = {row_idx for _, _, row_idx in eligible}
        target_replays = round(len(order) * replay_ratio)

        # Build donor slots (never drop hard-error rows; prioritize high-confidence easy slots).
        seen_first = set()
        easy_repeated, easy_unique, other_slots = [], [], []
        for pos, row_idx in enumerate(order):
            is_repeat = row_idx in seen_first
            seen_first.add(row_idx)
            if row_idx in hard_error_set:
                continue
            scored = scored_rows.get(row_idx)
            if scored is not None and scored['correct'] and scored['gold_probability'] >= easy_min_gold:
                (easy_repeated if is_repeat else easy_unique).append(pos)
            else:
                gold_p = scored['gold_probability'] if scored is not None else 0.0
                other_slots.append((gold_p, 1 if is_repeat else 0, pos))

        rng_global = _row_rng(seed, method, 'schedule')
        rng_global.shuffle(easy_repeated)
        rng_global.shuffle(easy_unique)
        other_slots.sort(key=lambda item: (-item[0], -item[1], item[2]))
        donor_pool = easy_repeated + easy_unique + [pos for _, _, pos in other_slots]
        max_possible = min(target_replays, len(eligible) * max_replays, len(donor_pool))
        if max_possible <= 0:
            raise ValueError('hard-error-replay 可替换槽位或回放配额为零')

        # Allocate replay copies round-robin over ranked hard-error rows.
        planned_copies = []
        for copy_k in range(1, max_replays + 1):
            for _, _, row_idx in eligible:
                if len(planned_copies) >= max_possible:
                    break
                planned_copies.append((row_idx, copy_k))
            if len(planned_copies) >= max_possible:
                break

        out = list(rows)
        replay_indices = []
        variant_counts = Counter()
        for row_idx, copy_k in planned_copies:
            row = rows[row_idx]
            scored = scored_rows[row_idx]
            rng = _row_rng(seed, f'{method}:copy:{copy_k}', row['id'])
            updated = deepcopy(row)
            updated['id'] = f"{row['id']}__aug/{method}/{copy_k}"
            updated['group_id'] = row.get('group_id', row['id'])
            applied = []

            q_key = (row['source_id'], row['question'])
            if (row['kind'] == 'noul' and row['options'] == ['no', 'yes']
                    and len(row['target']) == 2 and q_key in polarity_map and copy_k % 2 == 1):
                updated['question'] = polarity_map[q_key]
                updated['target'] = [row['target'][1], row['target'][0]]
                applied.append('polarity_flip')
                variant_counts['polarity_flip'] += 1
            elif q_key in question_map:
                q_variants = question_map[q_key]
                offset = rng.randrange(len(q_variants))
                updated['question'] = q_variants[(offset + copy_k - 1) % len(q_variants)]
                applied.append('question_variant')
                variant_counts['question_variant'] += 1

            v_key = (row['source_id'], tuple(row['options']))
            if row['kind'] == 'choice' and v_key in verbalizer_map:
                v_variants = verbalizer_map[v_key]
                offset = rng.randrange(len(v_variants))
                updated['options'] = list(v_variants[(offset + copy_k - 1) % len(v_variants)])
                applied.append('verbalizer_variant')
                variant_counts['verbalizer_variant'] += 1

            if shuffle_options and updated['kind'] in ('choice', 'multi-choice') and len(updated['options']) >= 2:
                perm = _non_identity_permutation(len(updated['options']), rng)
                updated['options'] = [updated['options'][i] for i in perm]
                updated['target'] = [updated['target'][i] for i in perm]
                applied.append('option_shuffle')
                variant_counts['option_shuffle'] += 1

            updated.setdefault('metadata', {})['augmentation'] = {
                'method': method,
                'parent_id': row['id'],
                'replay_copy': copy_k,
                'primary_brier': round(scored['brier'], 6),
                'primary_wrong_prob': round(scored['wrong_prob'], 6),
                'primary_nll': round(scored['nll'], 6),
                'applied_variants': applied,
            }
            replay_indices.append(len(out))
            out.append(derived_record(updated))
            by_source[row['source_id']] += 1

        chosen_donors = donor_pool[:len(replay_indices)]
        easy_donor_set = set(easy_repeated) | set(easy_unique)
        easy_donor_count = sum(1 for pos in chosen_donors if pos in easy_donor_set)
        rng_global.shuffle(replay_indices)
        new_order = list(order)
        for donor_pos, replay_idx in zip(chosen_donors, replay_indices, strict=True):
            new_order[donor_pos] = replay_idx

        return out, new_order, {
            'transformed_rows': len(replay_indices),
            'unchanged_rows': len(rows),
            'eligible_hard_errors': len(eligible),
            'filtered_by_max_nll': filtered_by_max_nll,
            'filtered_by_verifier': filtered_by_verifier,
            'target_replays': target_replays,
            'actual_replays': len(replay_indices),
            'easy_slots_replaced': easy_donor_count,
            'fallback_slots_replaced': len(replay_indices) - easy_donor_count,
            'variants_applied': dict(sorted(variant_counts.items())),
            'eligible_by_source': dict(sorted(eligible_by_source.items())),
            'transformed_by_source': dict(sorted(by_source.items())),
        }

    if method == 'decompose-multichoice':
        mapping = _load_decompose_approvals(config['approvals'])
        rate = config['apply_rate']
        neg_pos_ratio = config['neg_pos_ratio']
        zero_pos_neg = config['zero_positive_negatives']
        max_items = config['max_items_per_row']
        keep_orig = config['keep_original_ratio']
        replace_budget = config['replace_budget_ratio']

        active_set = set(order)
        out = list(rows)
        decomposed_indices_by_parent = {}
        decomposed_parents = set()
        generated_pos = 0
        generated_neg = 0

        for row_idx in sorted(active_set):
            row = rows[row_idx]
            key = (row['source_id'], row['question'])
            if row['kind'] != 'multi-choice' or key not in mapping:
                continue
            eligible_by_source[row['source_id']] += 1
            rng = _row_rng(seed, method, row['id'])
            if rng.random() >= rate:
                continue
            opts = row['options']
            target = row['target']
            pos_indices = [i for i, y in enumerate(target) if y == 1]
            neg_indices = [i for i, y in enumerate(target) if y == 0]
            if pos_indices:
                n_neg = min(len(neg_indices), round(len(pos_indices) * neg_pos_ratio))
            else:
                n_neg = min(len(neg_indices), zero_pos_neg)
            chosen_pos = list(pos_indices)
            rng.shuffle(chosen_pos)
            chosen_neg = rng.sample(neg_indices, n_neg) if n_neg > 0 else []

            # Interleave positive and negative items before capping by max_items so balance is preserved.
            selected_opts = []
            pi = ni = 0
            while len(selected_opts) < max_items and (pi < len(chosen_pos) or ni < len(chosen_neg)):
                if pi < len(chosen_pos):
                    selected_opts.append(chosen_pos[pi])
                    pi += 1
                if len(selected_opts) < max_items and ni < len(chosen_neg):
                    selected_opts.append(chosen_neg[ni])
                    ni += 1
            if not selected_opts:
                continue

            template = mapping[key]
            children = []
            for opt_idx in selected_opts:
                opt_text = opts[opt_idx]
                is_pos = target[opt_idx] == 1
                updated = deepcopy(row)
                updated['id'] = f"{row['id']}__aug/{method}/{opt_idx}"
                updated['group_id'] = row.get('group_id', row['id'])
                updated['kind'] = 'noul'
                updated['question'] = template.replace('{option}', opt_text)
                updated['options'] = ['no', 'yes']
                updated['target'] = [0, 1] if is_pos else [1, 0]
                updated.setdefault('metadata', {})['augmentation'] = {
                    'method': method,
                    'parent_id': row['id'],
                    'option_index': opt_idx,
                    'option_text': opt_text,
                    'is_positive': is_pos,
                }
                children.append(len(out))
                out.append(derived_record(updated))
                if is_pos:
                    generated_pos += 1
                else:
                    generated_neg += 1
            decomposed_indices_by_parent[row_idx] = children
            decomposed_parents.add(row_idx)
            by_source[row['source_id']] += len(children)

        if not decomposed_parents:
            raise ValueError('decompose-multichoice 未匹配到可拆解的多选题，请检查审批清单与数据')

        # Collect schedule positions of decomposed multi-choice rows and non-decomposed donor slots.
        mc_positions = [pos for pos, row_idx in enumerate(order) if row_idx in decomposed_parents]
        rng_sched = _row_rng(seed, method, 'schedule')
        shuffled_mc = list(mc_positions)
        rng_sched.shuffle(shuffled_mc)
        keep_mc_count = round(len(shuffled_mc) * keep_orig)
        vacated_mc = shuffled_mc[keep_mc_count:]

        # Flatten generated noul children round-robin across parents to maximize parent diversity.
        all_children = []
        max_len = max(len(v) for v in decomposed_indices_by_parent.values())
        parent_order = sorted(decomposed_indices_by_parent.keys())
        rng_sched.shuffle(parent_order)
        for depth in range(max_len):
            for p_idx in parent_order:
                kids = decomposed_indices_by_parent[p_idx]
                if depth < len(kids):
                    all_children.append(kids[depth])

        target_slots = len(vacated_mc) if replace_budget is None else max(len(vacated_mc), round(len(order) * replace_budget))
        donor_slots = list(vacated_mc)
        if target_slots > len(donor_slots):
            seen_first = set()
            extra_rep, extra_uniq = [], []
            for pos, row_idx in enumerate(order):
                is_rep = row_idx in seen_first
                seen_first.add(row_idx)
                if row_idx in decomposed_parents:
                    continue
                (extra_rep if is_rep else extra_uniq).append(pos)
            rng_sched.shuffle(extra_rep)
            rng_sched.shuffle(extra_uniq)
            donor_slots.extend((extra_rep + extra_uniq)[:target_slots - len(donor_slots)])

        actual_slots = min(len(donor_slots), len(all_children))
        chosen_donors = donor_slots[:actual_slots]
        chosen_children = all_children[:actual_slots]
        rng_sched.shuffle(chosen_children)

        new_order = list(order)
        sched_pos = sched_neg = 0
        for donor_pos, child_idx in zip(chosen_donors, chosen_children, strict=True):
            new_order[donor_pos] = child_idx
            if out[child_idx]['target'] == [0, 1]:
                sched_pos += 1
            else:
                sched_neg += 1

        return out, new_order, {
            'transformed_rows': len(all_children),
            'unchanged_rows': len(rows),
            'decomposed_parent_rows': len(decomposed_parents),
            'generated_noul_rows': len(all_children),
            'generated_positive_rows': generated_pos,
            'generated_negative_rows': generated_neg,
            'kept_original_mc_slots': keep_mc_count,
            'scheduled_noul_slots': actual_slots,
            'scheduled_positive_slots': sched_pos,
            'scheduled_negative_slots': sched_neg,
            'eligible_by_source': dict(sorted(eligible_by_source.items())),
            'transformed_by_source': dict(sorted(by_source.items())),
        }

    if method == 'robustness-transform':
        from jev_pipeline.stages.augmentation.robustness import ROBUSTNESS_TRANSFORMS

        transform_name = config['transform']
        transform_fn = ROBUSTNESS_TRANSFORMS[transform_name]
        rate = config['apply_rate']
        transform_cfg = config['transform_config']
        include_sources = set(config['include_sources']) if config.get('include_sources') else None
        exclude_sources = set(config['exclude_sources']) if config.get('exclude_sources') else set()
        skipped_by_filter = Counter()
        out = []
        for row in rows:
            src = row['source_id']
            if (include_sources is not None and src not in include_sources) or src in exclude_sources:
                skipped_by_filter[src] += 1
                out.append(row)
                continue
            if not has_content(row['state']):
                out.append(row)
                continue
            eligible_by_source[src] += 1
            rng = _row_rng(seed, f'{method}:{transform_name}', row['id'])
            if rng.random() < rate:
                updated = transform_fn(row, rng, transform_cfg)
                updated.setdefault('metadata', {})['augmentation'] = {
                    'method': method,
                    'transform': transform_name,
                    'parent_id': row['id'],
                }
                out.append(derived_record(updated))
                transformed += 1
                by_source[src] += 1
                continue
            out.append(row)
        return out, None, {
            'transform': transform_name,
            'transformed_rows': transformed,
            'unchanged_rows': len(rows) - transformed,
            'eligible_by_source': dict(sorted(eligible_by_source.items())),
            'transformed_by_source': dict(sorted(by_source.items())),
            'skipped_by_filter': dict(sorted(skipped_by_filter.items())),
        }

    raise ValueError('未知调度增强方法：' + method)


def _schedule_extremes(order, row_stats):
    first_position = {}
    for pos, row_index in enumerate(order):
        if row_index not in first_position:
            first_position[row_index] = pos
    extremes = {}
    for row_index, ref in row_stats.items():
        if row_index not in first_position:
            continue
        entry = {**ref, 'position': first_position[row_index]}
        for name, key in (('longest_candidate', 'tokens'), ('largest_input', 'total_tokens')):
            if name not in extremes or entry[key] > extremes[name][key]:
                extremes[name] = entry
    return extremes


def describe(method, path):
    config = load_config(method, path)
    output = Path(config['output'])
    return {
        'data_dir': str(output),
        'manifest': str(output / 'manifest.json'),
        'base_manifest': config['base_manifest'],
        'comparison_basis': 'sample_order',
        'arm': config['arm'],
    }


def _collect_extra_inputs(config):
    extra = []
    for key in ('approvals', 'question_approvals', 'verbalizer_approvals', 'polarity_approvals'):
        if config.get(key):
            extra.append(config[key])
    for key in ('annotations', 'verify_annotations'):
        if config.get(key):
            extra.extend(config[key])
    return extra


def prepare(method, path, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError('分词进程数必须为正整数')
    config = load_config(method, path)
    output = merged_data_directory(config['output'])
    if output.exists():
        raise FileExistsError(output)

    base_manifest, rows, order, input_paths = _load_base_rows(config['base_manifest'])
    input_paths.extend(_collect_extra_inputs(config))
    input_paths.append(config['recipe_path'])
    identities = [file_identity(item) for item in sorted(set(input_paths))]

    augmented, new_order, aug_stats = _transform_rows(config, rows, order)
    if new_order is None:
        if len(augmented) != len(rows):
            raise ValueError('增强后记录数与基础冻结训练文件不一致')
        effective_order = order
    else:
        if len(new_order) != len(order):
            raise ValueError('增强后日程长度与基础冻结训练预算不一致')
        if any(type(idx) is not int or not 0 <= idx < len(augmented) for idx in new_order):
            raise ValueError('增强后日程存在越界索引')
        effective_order = new_order

    base_dir = Path(config['base_manifest']).resolve().parent

    def _rebase_specs(specs):
        out_specs = []
        for spec in specs:
            resolved = _resolve_manifest_path(base_dir, spec['path'])
            checked_identity(resolved, spec)
            out_specs.append({**spec, 'path': str(resolved)})
        return out_specs

    validation_specs = _rebase_specs(base_manifest.get('validation', []))
    evaluation_specs = _rebase_specs(base_manifest.get('evaluation', []))

    with publication(output) as stage:
        stats = {'rows': 0, 'input_tokens': 0, 'maximum_input_tokens': 0}
        per_row = {}

        def record_chunk(chunk_rows, lengths, start_idx):
            idx = start_idx
            for row, (longest, total) in zip(chunk_rows, lengths, strict=True):
                per_row[idx] = {'id': row['id'], 'tokens': longest, 'total_tokens': total}
                stats['rows'] += 1
                stats['input_tokens'] += total
                stats['maximum_input_tokens'] = max(stats['maximum_input_tokens'], longest)
                idx += 1
            return idx

        model, limit = config['model'], config['max_length']
        stream = iter(augmented)
        row_idx = 0
        if workers == 1:
            for chunk in iter(lambda: list(islice(stream, 16)), []):
                row_idx = record_chunk(chunk, _measure_batch(chunk, model, limit), row_idx)
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                pending = deque()
                for chunk in iter(lambda: list(islice(stream, 16)), []):
                    pending.append((chunk, executor.submit(_measure_batch, chunk, model, limit)))
                    if len(pending) < 2 * workers:
                        continue
                    chunk_rows, future = pending.popleft()
                    row_idx = record_chunk(chunk_rows, future.result(), row_idx)
                while pending:
                    chunk_rows, future = pending.popleft()
                    row_idx = record_chunk(chunk_rows, future.result(), row_idx)

        train_spec = {**write_rows(stage / 'train.jsonl', augmented),
                      'path': str(output / 'train.jsonl')}
        if new_order is None:
            order_path = _resolve_manifest_path(base_dir, base_manifest['train_order']['path'])
            order_spec = {**base_manifest['train_order'], 'path': str(order_path)}
        else:
            order_file = stage / 'order.json'
            write_json(order_file, effective_order)
            order_spec = {**file_identity(order_file), 'path': str(output / 'order.json'),
                          'rows': len(effective_order)}

        print(f"分词完成 {method} ({train_spec['rows']} 题，变换 {aug_stats['transformed_rows']} 题)",
              file=sys.stderr, flush=True)

        extremes = _schedule_extremes(effective_order, per_row)
        sampling_receipt = {
            'unique_rows': len(augmented),
            'budget': len(effective_order),
            'repeated_draws': len(effective_order) - len(set(effective_order)),
            'source_counts': dict(sorted(Counter(augmented[idx]['source_id'] for idx in effective_order).items())),
            **stats,
            **extremes,
            **aug_stats,
        }
        write_json(stage / 'sampling-receipt.json', sampling_receipt)

        manifest = {
            'arm': config['arm'],
            'seed': config['seed'],
            'train': [train_spec],
            'train_order': order_spec,
            'validation': validation_specs,
            'evaluation': evaluation_specs,
        }
        write_json(stage / 'manifest.json', manifest)

        receipt = {
            'status': 'prepared',
            'method': method,
            'protocol': config['protocol'],
            'arm': config['arm'],
            'seed': config['seed'],
            'model': config['model'],
            'max_length': config['max_length'],
            'base_manifest': config['base_manifest'],
            'inputs': identities,
            'training': sampling_receipt,
        }
        if any(file_identity(item['path']) != item for item in identities):
            raise ValueError('冻结期间输入文件发生变化')
        write_json(stage / 'augmentation-receipt.json', receipt)

    return {
        'data_dir': str(output),
        'manifest': str(output / 'manifest.json'),
        'base_manifest': config['base_manifest'],
        'comparison_basis': 'sample_order',
        'arm': config['arm'],
        'training': sampling_receipt,
    }
