import argparse
from itertools import islice
import json
from pathlib import Path

from evaluators.mixture_data import freeze
from training.data.catalog import source_records
from training.data.mixture.prepare import prepare as prepare_mixture
from training.data.mixture.recipe import data_recipe, read_config
from training.data.storage import merged_data_directory, source_data_path
from .sampling import selection_score


def preview(config, limit):
    if limit < 1:
        raise ValueError('预览数量必须为正整数')
    recipe = read_config(config)
    originals = {entry['idx']: (entry, row) for entry, row in islice(source_records(recipe['manifest']), limit)}
    records = []
    with source_data_path(recipe['annotation']).open() as stream:
        for raw in stream:
            annotation = json.loads(raw)
            pair = originals.pop(annotation['idx'], None)
            if pair is None:
                continue
            entry, row = pair
            if (entry['id'], entry['source'], row['kind'], row['target']) != (
                    str(annotation['id']), annotation['source_id'], annotation['kind'], annotation['target']):
                raise ValueError('难度标注与源记录不同：' + entry['id'])
            score, difficulty = selection_score(annotation)
            records.append({**entry, 'score': score, 'difficulty': difficulty})
            if not originals:
                break
    if len(records) != limit:
        raise ValueError('预览记录缺少源数据或难度标注')
    print(json.dumps({'event': 'source_preview', 'records': records}, ensure_ascii=False))


def prepare(config):
    raw = read_config(config)
    if 'data_recipe' in raw:
        raise ValueError('此配置引用已准备的冻结日程')
    recipe = data_recipe(raw)
    root = merged_data_directory(recipe['data_dir'])
    evaluation = root.with_name(root.name + '-evaluation')
    if not evaluation.exists():
        freeze({**raw, 'max_length': recipe['max_length']}, evaluation)
    recipe['evaluation_manifest'] = str(evaluation / 'manifest.json')
    return prepare_mixture(recipe)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--preview', type=int)
    actions.add_argument('--refill-validation', type=Path, metavar='OUTPUT')
    args = parser.parse_args()
    if args.preview is not None:
        preview(args.config, args.preview)
    elif args.refill_validation:
        raw = read_config(args.config)
        freeze({**raw, 'max_length': raw['training']['max_length']}, args.refill_validation)
    else:
        print(json.dumps(prepare(args.config), ensure_ascii=False))


if __name__ == '__main__':
    main()
