from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

from training.data.materials import material_keys
from training.data.catalog import EXCLUDED_GRC_TRAINING_SOURCES, source_manifest, source_records
from training.data.difficulty.annotations import annotation_index
from training.data.model_inputs import encoded_lengths, normalize
from training.data.difficulty.sampling import weighted_schedule
from training.data.launch_data import normalize_case
from training.data.storage import MERGED_ROOT, data_path, file_identity, merged_data_directory, read_json, write_json
from .files import frozen_evaluation, publication, write_rows
from .sampling import band_indices, check_draws, dimensions, eligible, grouped_schedule
from .task_types import task_classifier
from .recipe import data_recipe


def frozen_orders(recipe):
    root = merged_data_directory(recipe['replay_from'])
    if read_json(root / 'manifest.json')['status'] != 'prepared':
        raise ValueError('参照日程尚未完成')
    frozen = data_recipe(read_json(root / 'frozen-configuration.json'))
    fields = ('seed', 'budget', 'manifest')
    if any(recipe.get(key) != frozen.get(key) for key in fields):
        raise ValueError('复用日程需要相同的分组输入、随机种子和预算')
    references = read_json(root / 'training-references.json')
    quotas = read_json(root / 'source-quotas.json')
    result, expected = {}, {}
    for name, arm in recipe['arms'].items():
        if arm != frozen['arms'].get(name):
            continue
        used = dimensions(arm.get('group'))
        fields = []
        if 'difficulty' in used or 'weights' in arm:
            fields.extend(('model', 'annotation', 'sampling'))
        if 'task_type' in used:
            fields.extend(('task_type_map', 'task_family', 'task_families'))
        if any(recipe.get(key) != frozen.get(key) for key in fields):
            continue
        folder = root / name
        spec = read_json(folder / 'manifest.json')['train_order']
        order = read_json(data_path(folder / spec['path'], MERGED_ROOT))
        if len(order) != recipe['budget'] or any(type(i) is not int or not 0 <= i < len(references) for i in order):
            raise ValueError(f'{name} 的历史顺序无效')
        indices = []
        for i in order:
            row = references[i]
            idx = row['idx']
            expected[idx] = (row['source'], row['id'], row.get('score'))
            indices.append(idx)
        receipt = read_json(folder / 'sampling-receipt.json')
        check_draws(recipe, arm, references, order, receipt)
        result[name] = indices, receipt['strata'], quotas[name]
    return result, expected


def schedules(recipe, preview=False):
    manifest = source_manifest(recipe['manifest'])
    arms = recipe['arms']
    used = set().union(*(dimensions(arm.get('group')) for arm in arms.values()))
    annotations = None
    if 'difficulty' in used or any('weights' in arm for arm in arms.values()):
        annotations = annotation_index(recipe, manifest)
    replay, expected = frozen_orders(recipe) if recipe.get('replay_from') else ({}, {})
    columns = {'source': [], 'domain': []}
    if 'task_type' in used:
        classify = task_classifier(recipe)
        columns['task_type'] = []
    if 'difficulty' in used:
        bands = band_indices(annotations[0]['score'], recipe['sampling']['probability_cuts'])
        names = ('0', '1', '2', '3')
        columns['difficulty'] = [names[band] for band in bands]
    for entry, row in source_records(recipe['manifest']):
        if row.get('split') not in ('train', 'training'):
            raise ValueError(f"来源清单包含非训练记录：{entry['id']}")
        if annotations is not None:
            scored = annotations[0][entry['idx']]
            if (scored['id'], scored['source']) != (entry['id'], entry['source']):
                raise ValueError(f"难度标注与源记录身份不同：{entry['id']}")
        if entry['idx'] in expected:
            source, identifier, score = expected.pop(entry['idx'])
            if ((entry['source'], entry['id']) != (source, identifier)
                    or (score is not None and annotations is not None and scored['score'] != score)):
                raise ValueError('冻结样本身份或难度分数发生变化：' + entry['id'])
        columns['source'].append(entry['source'])
        columns['domain'].append(entry['domain'])
        if 'task_type' in used:
            columns['task_type'].append(classify(entry, row))
    if expected:
        raise ValueError('冻结日程包含已缺失的源记录')
    orders, audits, quotas = {}, {}, {}
    population = Counter(columns['source'])
    for name, arm in arms.items():
        unknown = (set(arm.get('sources', [])) | (set(arm['exclude']) - EXCLUDED_GRC_TRAINING_SOURCES)) - population.keys()
        if unknown:
            raise ValueError(f'{name} 引用未知来源：{sorted(unknown)}')
        if name in replay:
            orders[name], audits[name], quotas[name] = replay[name]
        elif 'weights' in arm:
            orders[name], audits[name], quotas[name] = weighted_schedule(
                *annotations, recipe['budget'], arm, recipe['sampling'], recipe['seed'])
        else:
            orders[name], audits[name] = grouped_schedule(columns, arm, recipe['budget'], recipe['seed'], preview=preview)
            if not preview:
                counts = Counter(columns['source'][idx] for idx in orders[name])
                entries = {source: {'population': total, 'draws': counts[source],
                                    'share': counts[source] / recipe['budget']}
                           for source, total in population.items() if eligible(arm, source)}
                quotas[name] = {'sources': len(entries), 'entries': entries}
    return columns, annotations, orders, audits, quotas


@lru_cache(maxsize=1)
def preparation_tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, local_files_only=True)


def encode_selected(batch, model):
    tokenizer = preparation_tokenizer(model)
    result = []
    for entry, original in batch:
        row = normalize_case(original, entry['path'])
        row['source_id'], row['domain'] = entry['source'], entry['domain']
        row.update(normalize(original))
        if row['id'] != entry['id'] or row['target'] != original['target']:
            raise ValueError(f"训练记录身份或目标发生变化：{entry['id']}")
        result.append((entry, row, *encoded_lengths(tokenizer, row)))
    return result


def selected_inputs(recipe, selected, workers):
    if workers < 1:
        raise ValueError('分词进程数量必须为正整数')
    pending = deque()
    batch = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for entry, original in source_records(recipe['manifest']):
            if entry['idx'] not in selected:
                continue
            batch.append((entry, original))
            if len(batch) == 16:
                pending.append(executor.submit(encode_selected, batch, recipe['model']))
                batch = []
                if len(pending) >= 2 * workers:
                    yield from pending.popleft().result()
        if batch:
            pending.append(executor.submit(encode_selected, batch, recipe['model']))
        while pending:
            yield from pending.popleft().result()


def prepare(recipe, workers=1):
    output = merged_data_directory(recipe['data_dir'])
    evaluation = frozen_evaluation(recipe['evaluation_manifest'])
    reserved = set()
    for items in evaluation.values():
        for spec in items:
            count = 0
            with Path(spec['path']).open() as stream:
                for line in stream:
                    record = json.loads(line)
                    if record['split'] in ('train', 'training'):
                        raise ValueError('冻结评测集中包含训练划分')
                    reserved.update(material_keys(record))
                    count += 1
            if count != spec['rows']:
                raise ValueError('冻结评测集的记录数量发生变化')
    manifest = source_manifest(recipe['manifest'])
    inputs = [file_identity(path) for path in {s['path'] for s in manifest['sources']} | {recipe['manifest']}]
    for key in ('annotation', 'annotation_summary', 'task_type_map', 'evaluation_manifest'):
        if key in recipe:
            inputs.append(file_identity(recipe[key]))
    columns, annotations, orders, audits, quotas = schedules(recipe)
    selected = set().union(*(set(order) for order in orders.values()))
    references, pool, positions = [], [], {}
    for entry, row, longest, total in selected_inputs(recipe, selected, workers):
        idx = entry['idx']
        if material_keys(row) & reserved:
            raise ValueError(f"训练记录与冻结评测集材料重叠：{entry['id']}")
        if not 0 < longest <= recipe['max_length']:
            raise ValueError(f"完整输入超过模型窗口：{entry['id']}")
        reference = {**entry, **{key: values[idx] for key, values in columns.items()},
                     'tokens': longest, 'total_tokens': total}
        if annotations is not None:
            scored = annotations[0][idx]
            if (longest, total) != (scored['tokens'], scored['total_tokens']):
                raise ValueError(f"实际输入长度与难度标注不同：{entry['id']}")
            reference.update(stratum=int(scored['stratum']), score=float(scored['score']))
        positions[idx] = len(pool)
        pool.append(row)
        references.append(reference)
        if len(references) % 4096 == 0:
            print(f'完整输入分词 {len(references)}/{len(selected)}', flush=True)
    if len(pool) != len(selected) or len({row['id'] for row in pool}) != len(pool):
        raise ValueError('训练样本缺失或 ID 重复')
    if any(file_identity(item['path']) != item for item in inputs):
        raise ValueError('准备期间来源文件发生变化')
    with publication(output) as stage:
        train = write_rows(stage / 'train.jsonl', pool)
        train['path'] = str(output / 'train.jsonl')
        write_json(stage / 'training-references.json', references)
        write_json(stage / 'frozen-configuration.json', recipe)
        if quotas:
            write_json(stage / 'source-quotas.json', quotas)
        if annotations is not None:
            write_json(stage / 'source-statistics.json', annotations[2])
        for name, indices in orders.items():
            order = [positions[idx] for idx in indices]
            directory = stage / name
            directory.mkdir()
            write_json(directory / 'order.json', order)
            receipt = {'source_counts': dict(Counter(references[i]['source'] for i in order)),
                       'strata': audits[name], 'unique_rows': len(set(order)), 'repeated_draws': len(order)-len(set(order)),
                       'input_tokens': sum(references[i]['total_tokens'] for i in order),
                       'maximum_input_tokens': max(references[i]['tokens'] for i in order)}
            parent = recipe['parents'].get(name)
            if parent:
                current_draws, parent_draws = Counter(indices), Counter(orders[parent])
                receipt['parent'] = parent
                receipt['added_draws'] = sum((current_draws - parent_draws).values())
                receipt['removed_draws'] = sum((parent_draws - current_draws).values())
                receipt['added_samples'] = len(current_draws.keys() - parent_draws.keys())
                receipt['removed_samples'] = len(parent_draws.keys() - current_draws.keys())
            check_draws(recipe, recipe['arms'][name], references, order, receipt)
            write_json(directory / 'sampling-receipt.json', receipt)
            spec = {**file_identity(directory / 'order.json'), 'path': str(output / name / 'order.json'), 'rows': len(order)}
            write_json(directory / 'manifest.json', {'train': [train], **evaluation, 'train_order': spec,
                       'arm': name, 'seed': recipe['seed']})
        report = {'status': 'prepared', 'recipe': recipe, 'inputs': inputs, 'arms': list(orders),
                  'shared': {'train': train, **evaluation},
                  'unique_train_rows': len(pool), 'budget': recipe['budget']}
        write_json(stage / 'manifest.json', report)
    return {'data_dir': str(output), 'arms': list(orders), 'unique_train_rows': len(pool)}
