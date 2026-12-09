import csv
from fnmatch import fnmatchcase
from functools import lru_cache
import json
from pathlib import Path
import re


def task_classifier(recipe):
    rules = []
    if 'task_type_map' in recipe:
        with Path(recipe['task_type_map']).open(encoding='utf-8-sig', newline='') as stream:
            rules = list(csv.DictReader(stream))

    @lru_cache(maxsize=16384)
    def lookup(family, source, task, question, kind):
        fields = dict(family=family, source=source, subtask=task, question_id=question, kind=kind)
        matched = [rule for rule in rules if all(any(fnmatchcase(value, pattern)
                   for pattern in rule[key].split(';')) for key, value in fields.items())]
        if len(matched) > 1:
            raise ValueError(f'任务类型规则重复：{fields}')
        return matched[0]['task_type'] if matched and matched[0]['status'] == 'mapped' else None

    def classify(entry, row):
        meta = row.get('metadata', {})
        explicit = row.get('task_type') or meta.get('task_type')
        if explicit or not rules:
            return explicit
        family = recipe.get('task_families', {}).get(entry['source'], recipe.get('task_family'))
        if not family:
            return None
        task = (row.get('task_id') or meta.get('source_meta', {}).get('task_id') or meta.get('native_task')
                or meta.get('original_record_fields', {}).get('task_id') or meta.get('sampling_task')
                or meta.get('task') or meta.get('category') or 'unspecified')
        source = row.get('source_id') or meta.get('source_meta', {}).get('source_id') or entry['source']
        if family == 'ant' and '/data/jev/antgroup/' in entry['path']:
            source = 'antgroup/' + str(Path(entry['path']).parent).split('/data/jev/antgroup/', 1)[1]
        if family == 'multi_choice.synthetic':
            task = meta['family']
        question = str(meta.get('question_id') or row.get('question_key') or '')
        if source == 'sponsor-segment-control-v1':
            question = ''
        if source == 'painting-geometry-v1':
            question = re.sub(r'^x\d+_y\d+', 'pixel', question)
        if not isinstance(task, str):
            task = json.dumps(task, ensure_ascii=False, sort_keys=True)
        return lookup(family, source, task, question, row.get('kind') or row['question']['type'])

    return classify
