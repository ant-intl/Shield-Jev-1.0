from collections import Counter
import json

from training.data.catalog import source_manifest, validate_training_manifest
from training.data.storage import MERGED_ROOT, data_path, file_identity, merged_data_directory, source_data_path
from training.data.storage import read_json
from training.data.model_inputs import normalize
from .recipe import data_recipe, read_config
from .sampling import check_draws
from .files import frozen_evaluation


def verify(config, rows=16, reference=None):
    if rows < 1:
        raise ValueError('抽查数量必须为正整数')
    raw = read_config(config)
    recipe = data_recipe(raw)
    root = merged_data_directory(recipe['data_dir'])
    saved = read_json(root / 'manifest.json')
    if saved['status'] != 'prepared':
        raise ValueError('数据准备尚未完成')
    frozen = data_recipe(saved['recipe'] if 'recipe' in saved else read_json(root / 'frozen-configuration.json'))
    if (any(value != frozen.get(key) for key, value in recipe.items() if key != 'arms')
            or any(arm != frozen['arms'].get(name) for name, arm in recipe['arms'].items())):
        raise ValueError('验收配方与冻结数据不同')
    for identity in saved.get('inputs', []):
        if file_identity(identity['path']) != identity:
            raise ValueError('选数输入发生变化：' + identity['path'])
    evaluation = frozen_evaluation(frozen['evaluation_manifest']) if 'evaluation_manifest' in frozen else {}
    manifest = source_manifest(recipe['manifest'])
    references = read_json(root / 'training-references.json')
    if reference is not None:
        reference = merged_data_directory(reference)
        previous_arms = read_json(reference / 'manifest.json')['arms']
        if not recipe['arms'].keys() & set(previous_arms):
            raise ValueError('参照日程没有同名实验组')
        previous = read_json(reference / 'training-references.json')
    quotas = read_json(root / 'source-quotas.json') if (root / 'source-quotas.json').exists() else {}
    inspected = 0
    with (root / 'train.jsonl').open() as stream:
        for item in references[:rows]:
            row = json.loads(next(stream))
            path = source_data_path(item['path'])
            with path.open('rb') as source:
                source.seek(item['offset'])
                original = json.loads(source.readline())
            if str(original['id']) != row['id'] or row['source_id'] != item['source'] or row['id'] != item['id']:
                raise ValueError('训练记录与源数据身份不同：' + row['id'])
            compiled = normalize(original)
            if any(row[key] != compiled[key] for key in ('state', 'question', 'options', 'target', 'kind')):
                raise ValueError('训练记录改变源数据：' + row['id'])
            inspected += 1
    arms = {}
    for name, arm in recipe['arms'].items():
        folder = root / name
        schedule = read_json(folder / 'manifest.json')
        validate_training_manifest(folder / 'manifest.json', require_merged=True)
        if any(schedule[key] != specs for key, specs in evaluation.items()):
            raise ValueError('实验组的评测输入与冻结评测清单不同：' + name)
        spec = schedule['train_order']
        order = read_json(data_path(folder / spec['path'], MERGED_ROOT))
        if (spec['rows'] != len(order) or len(schedule['train']) != 1
                or (folder / schedule['train'][0]['path']).resolve() != root / 'train.jsonl'
                or schedule['train'][0]['rows'] != len(references)):
            raise ValueError('冻结日程与共享训练文件不一致：' + name)
        receipt = read_json(folder / 'sampling-receipt.json')
        counts = check_draws(recipe, arm, references, order, receipt)
        if name in quotas and counts != Counter({s: v['draws'] for s, v in quotas[name]['entries'].items()}):
            raise ValueError('来源配额不同：' + name)
        arms[name] = {'rows': len(order), 'sources': len(counts), 'unique_rows': len(set(order))}
        if 'task_type' in references[0] and 'domain' in references[0]:
            arms[name].update(domain_counts=Counter(references[i]['domain'] for i in order),
                              task_counts=Counter(references[i]['task_type'] for i in order),
                              maximum_input_tokens=receipt['maximum_input_tokens'],
                              input_tokens=receipt['input_tokens'])
        if reference is not None and name in previous_arms:
            original = read_json(reference / name / 'manifest.json')['train_order']
            previous_order = read_json(data_path(reference / name / original['path'], MERGED_ROOT))
            if len(previous_order) != len(order):
                raise ValueError('参照日程的长度不同：' + name)
            for step, (left, right) in enumerate(zip(order, previous_order, strict=True)):
                if any(references[left][key] != previous[right][key] for key in ('source', 'id')):
                    raise ValueError(f'{name} 的第 {step + 1} 次抽样与参照日程不同')
            arms[name]['matched_reference'] = str(reference)
    result = {'status': 'passed', 'source_manifest': recipe['manifest'],
              'source_rows': manifest['training_rows'], 'unique_train_rows': len(references),
              'inspected_records': inspected, 'arms': arms}
    return result


