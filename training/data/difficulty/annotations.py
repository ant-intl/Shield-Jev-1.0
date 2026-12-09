from collections import Counter, defaultdict
import json
import math

import numpy as np

from training.data.storage import source_data_path
from .nll import measure
from .sampling import selection_score, stratum_key
from .storage import read_json


def annotation_index(recipe, manifest):
    count = manifest['training_rows']
    dtype = [('stratum', 'i4'), ('score', 'f8'), ('id', object), ('source', object),
             ('tokens', 'i4'), ('total_tokens', 'i8')]
    values = np.empty(count, dtype=dtype)
    seen = np.zeros(count, dtype=bool)
    strata, positions = {}, defaultdict(list)
    stats = defaultdict(lambda: {'rows': 0, 'difficulty_sum': 0.})
    with source_data_path(recipe['annotation']).open('rb') as stream:
        for raw in stream:
            row = json.loads(raw)
            idx = row['idx']
            if not 0 <= idx < count or seen[idx] or row['temperature'] != 1 or row['truncation']:
                raise ValueError('难度记录身份或完整输入标记无效')
            seen[idx] = True
            if not math.isclose(measure(row, row['logits'])['nll'], row['nll'], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('原始 NLL 复算不同')
            score, difficulty = selection_score(row)
            key = stratum_key(row)
            code = strata.setdefault(key, len(strata))
            positions[code].append(idx)
            values[idx] = (code, score, str(row['id']), row['source_id'], row['input_tokens'], row['total_input_tokens'])
            stats[row['source_id']]['rows'] += 1
            stats[row['source_id']]['difficulty_sum'] += difficulty
    summary = read_json(source_data_path(recipe['annotation_summary']))
    if summary['status'] != 'complete' or summary['rows'] != count:
        raise ValueError('难度标注尚未完成或记录数量不符')
    if not seen.all() or Counter({s: v['rows'] for s, v in stats.items()}) != Counter(
            {s['dataset']: s['train_rows'] for s in manifest['sources']}):
        raise ValueError('评分覆盖与来源清单不同')
    groups = {code: (key, np.asarray(sorted(positions[code]), dtype=np.int64)) for key, code in strata.items()}
    return values, groups, dict(stats)
