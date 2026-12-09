import json
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

from core.api import request_from_compiled
from core.records import canonical_record, model_record
from evaluators.groups import catalog_members

from training.data.audit_structure import has_content
from training.data.catalog import (
    EXCLUDED_GRC_TRAINING_SOURCES,
    source_manifest,
    source_records,
)
from training.data.materials import canonical_text
from training.data.model_inputs import encoded_lengths
from training.data.storage import (
    file_identity,
    merged_data_directory,
    read_json,
    write_json,
)

from .files import publication, write_rows
from .prepare import preparation_tokenizer
from .quota import allocate
from .sampling import check_draws, grouped_schedule

ARMS = ('baseline', 'mixed', 'replacement')


def template_key(row):
    return row['source_id'], row['question']


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    for name in ('catalog', 'approvals'):
        config[name] = str((path.parent / config[name]).resolve())
    quotas = config['source_quotas']
    if (config['protocol'] != 'question-variants-v1' or not quotas
            or any(type(count) is not int or count <= 0 for count in quotas.values())
            or quotas.keys() & EXCLUDED_GRC_TRAINING_SOURCES):
        raise ValueError('题面改写配方或来源配额无效')
    for field in ('max_length', 'train_variants', 'max_templates_per_source'):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f'{field} 必须为正整数')
    if type(config['seed']) is not int or not 0 < config['mixed_original_share'] < 1:
        raise ValueError('随机种子或混合组原题面比例无效')
    return config


def source_pool(config):
    refs, templates = [], Counter()
    identifiers = {}
    for entry, original in source_records(config['manifest'], sources=config['source_quotas']):
        source = entry['source']
        if original.get('split') not in ('train', 'training') or not has_content(original['state']):
            raise ValueError(f"训练来源的划分或材料无效：{entry['id']}")
        question = original['question']
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"训练记录缺少文本题面：{entry['id']}")
        key = source, question
        templates[key] += 1
        refs.append({**entry, 'template': identifiers.setdefault(key, str(len(identifiers)))})
    counts = Counter(source for source, _ in templates)
    if any(count > config['max_templates_per_source'] for count in counts.values()):
        raise ValueError('来源的不同题面数超出配方限制')
    return refs, templates, identifiers


def template_inventory(config):
    _, templates, _ = source_pool(config)
    return [{'source_id': source, 'question': question, 'train_rows': count}
            for (source, question), count in sorted(templates.items())]


def reviewed_templates(config):
    reviewed = {}
    for item in read_json(config['approvals'])['templates']:
        key = item['source_id'], item['question']
        if (not isinstance(key[1], str) or not key[1].strip() or key in reviewed
                or item['source_id'] not in config['source_quotas']):
            raise ValueError('审批清单包含重复题面或配方外来源')
        entries = item['train']
        if len(entries) != config['train_variants'] or any(
                not all(isinstance(entry.get(name), str) and entry[name].strip()
                        for name in ('text', 'reviewed_by', 'review_reference')) for entry in entries):
            raise ValueError('每条训练变体都需要正文、确认人和确认记录')
        texts = tuple(entry['text'] for entry in entries)
        normalized = {canonical_text(text) for text in texts}
        if len(normalized) != len(texts) or canonical_text(key[1]) in normalized:
            raise ValueError('变体与同池题面或原题面重复')
        reviewed[key] = texts
    if not reviewed:
        raise ValueError('缺少已确认的训练变体')
    return reviewed


def with_question(row, question):
    compiled = {**model_record(row), 'question': question}
    key, definition = request_from_compiled(compiled)
    metadata = dict(row['metadata'])
    metadata.pop('inference_request', None)
    metadata['original_request'] = {'key': key, 'definition': definition}
    rewritten = {**row, 'question': question, 'metadata': metadata}
    rewritten.pop('compiled_request_sha256', None)
    return canonical_record(rewritten, compiled=compiled)


def training_questions(rows, reviewed, share, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[template_key(row)].append(row['id'])
    original_counts = allocate({key: len(ids) for key, ids in groups.items()}, round(len(rows) * share))
    originals, replacements = set(), {}
    for key, ids in sorted(groups.items()):
        rng = Random(json.dumps([seed, *key], ensure_ascii=False))
        ids.sort()
        rng.shuffle(ids)
        originals.update(ids[:original_counts[key]])
        variants = reviewed[key]
        for group in (ids[:original_counts[key]], ids[original_counts[key]:]):
            for position, identifier in enumerate(group):
                replacements[identifier] = variants[position % len(variants)]
    return originals, replacements


def selected_rows(refs):
    with ExitStack() as stack:
        handles = {name: stack.enter_context(Path(name).open('rb')) for name in {ref['path'] for ref in refs}}
        for ref in refs:
            stream = handles[ref['path']]
            stream.seek(ref['offset'])
            raw = json.loads(stream.read(ref['size']))
            if str(raw['id']) != ref['id']:
                raise ValueError('冻结日程与源数据身份不同：' + ref['id'])
            yield canonical_record({**raw, 'source_id': ref['source'], 'domain': ref['domain']}, role='train')


def measure_batch(rows, model, limit):
    tokenizer = preparation_tokenizer(model)
    result = [encoded_lengths(tokenizer, row) for row in rows]
    for row, (longest, _) in zip(rows, result, strict=True):
        if not 0 < longest <= limit:
            raise ValueError('完整候选输入超过模型窗口：' + row['id'])
    return result


def measured(rows, config, executor, workers, stats):
    model, limit = config['model'], config['max_length']
    pending = deque()
    for chunk in iter(lambda: list(islice(rows, 16)), []):
        pending.append((chunk, executor.submit(measure_batch, chunk, model, limit)))
        if len(pending) < 2 * workers:
            continue
        yield from measured_chunk(pending.popleft(), stats)
    while pending:
        yield from measured_chunk(pending.popleft(), stats)


def measured_chunk(pending, stats):
    rows, future = pending
    for row, (longest, total) in zip(rows, future.result(), strict=True):
        ref = {'id': row['id'], 'position': stats['rows'], 'tokens': longest, 'total_tokens': total}
        for name, key in (('longest_candidate', 'tokens'), ('largest_input', 'total_tokens')):
            if name not in stats or ref[key] > stats[name][key]:
                stats[name] = ref
        stats['rows'] += 1
        stats['input_tokens'] += total
        stats['maximum_input_tokens'] = max(stats['maximum_input_tokens'], longest)
        yield row


def frozen_file(stage, output, name, rows):
    return {**write_rows(stage / name, rows), 'path': str(output / name)}


def prepare(config, workers):
    if workers < 1:
        raise ValueError('分词进程数必须为正整数')
    reviewed = reviewed_templates(config)
    output = merged_data_directory(config['data_dir'])
    if output.exists():
        raise FileExistsError(output)
    catalog_path = Path(config['catalog'])
    catalog = read_json(catalog_path)
    if catalog['protocol'] != 'decision-record-v1':
        raise ValueError('正式评测目录的记录协议不符')
    selected = set(config['source_quotas'])
    bench_specs = catalog_members(catalog, ['ALL_GRC'], 'standard')
    bench_sources = set().union(*(spec['sources'] for spec in bench_specs))
    if selected - bench_sources or not bench_sources - selected:
        raise ValueError('正式评测目录缺少试点或其余来源')
    sources = source_manifest(config['manifest'])['sources']
    paths = {config[key] for key in ('manifest', 'approvals', 'catalog')}
    paths.update(item['path'] for item in sources if item['dataset'] in selected)
    benchmark_inputs = sorted({str(catalog_path.parent / item['path']) for item in bench_specs})
    paths.update(benchmark_inputs)
    identities = [file_identity(path) for path in sorted(paths)]

    refs, templates, identifiers = source_pool(config)
    if reviewed.keys() != templates.keys():
        raise ValueError('已确认的题面范围与正式训练模板不一致')
    budget = sum(config['source_quotas'].values())
    counts_by_source = defaultdict(dict)
    for key, count in templates.items():
        counts_by_source[key[0]][identifiers[key]] = count
    children = {source: {'by': 'template', 'shares': {key: count / sum(counts.values()) for key, count in counts.items()}}
                for source, counts in counts_by_source.items()}
    arm = {'sources': sorted(selected), 'exclude': sorted(EXCLUDED_GRC_TRAINING_SOURCES),
           'group': {'by': 'source', 'children': children,
                     'shares': {name: count / budget for name, count in config['source_quotas'].items()}}}
    seed = config['seed']
    columns = {key: [ref[key] for ref in refs] for key in ('source', 'template')}
    order, strata = grouped_schedule(columns, arm, budget, seed)
    refs = [refs[index] for index in order]
    order = list(range(budget))
    training = list(selected_rows(refs))
    if len({row['id'] for row in training}) != budget:
        raise ValueError('冻结训练日程包含重复题号')
    originals, replacements = training_questions(training, reviewed, config['mixed_original_share'], seed)
    receipt = {'source_counts': dict(Counter(ref['source'] for ref in refs)), 'strata': strata,
               'unique_rows': len(refs), 'repeated_draws': 0}
    recipe = {'protocol': 'mixture-v1', 'model': config['model'], 'seed': seed, 'budget': budget}
    check_draws(recipe, arm, refs, order, receipt)

    with publication(output) as stage, ProcessPoolExecutor(max_workers=workers) as executor:
        def publish(name, rows):
            stats = {'rows': 0, 'input_tokens': 0, 'maximum_input_tokens': 0}
            item = frozen_file(stage, output, name, measured(iter(rows), config, executor, workers, stats))
            print(f"分词完成 {name}，共 {item['rows']} 题", file=sys.stderr, flush=True)
            return item, dict(stats)

        write_json(stage / 'order.json', order)
        order_spec = {**file_identity(stage / 'order.json'), 'path': str(output / 'order.json'), 'rows': budget}
        write_json(stage / 'training-references.json', refs)
        write_json(stage / 'reviewed-templates.json', read_json(config['approvals']))
        write_json(stage / 'source-templates.json', [
            {'template': identifier, 'source_id': source, 'question': question, 'train_rows': templates[source, question]}
            for (source, question), identifier in identifiers.items()])
        training_stats = {}
        for name, unchanged in zip(ARMS, (replacements.keys(), originals, set()), strict=True):
            folder = stage / name
            folder.mkdir()
            rows = (row if row['id'] in unchanged else with_question(row, replacements[row['id']]) for row in training)
            train, stats = publish(name + '/train.jsonl', rows)
            training_stats[name] = {**receipt, **stats, 'original_questions': len(unchanged)}
            write_json(folder / 'sampling-receipt.json', training_stats[name])
            write_json(folder / 'manifest.json', {'arm': name, 'seed': seed, 'train': [train],
                       'train_order': order_spec, 'validation': [], 'evaluation': []})

        for spec in catalog['datasets']:
            spec['path'] = str((catalog_path.parent / spec['path']).absolute())
        write_json(stage / 'benchmark-catalog.json', catalog)
        manifest = {'status': 'prepared', 'recipe': recipe, 'arms': list(ARMS), 'budget': budget,
                    'inputs': identities, 'benchmark_inputs': benchmark_inputs,
                    'training': training_stats}
        if any(file_identity(item['path']) != item for item in identities):
            raise ValueError('冻结期间输入文件发生变化')
        write_json(stage / 'manifest.json', manifest)
    return {'data_dir': str(output), **manifest}
