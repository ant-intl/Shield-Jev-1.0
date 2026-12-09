import hashlib
import json
from pathlib import Path
from training.data.storage import read_json, write_json as write_json
from training.runtime.experiment_paths import experiment_output


def scoring_outputs(config):
    return {**config, **{key: str(experiment_output(config[key]))
                        for key in ('output_dir', 'annotation_dir') if key in config}}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def load_config(path):
    config = read_json(path)
    required = {'version', 'manifest', 'baseline', 'output_dir', 'devices', 'commit_rows',
                'candidate_token_budget', 'tokenizer_threads', 'max_input_tokens'}
    if set(config) != required or config['version'] != 1:
        raise ValueError('难度标注配置字段无效')
    if (not config['devices'] or len(set(config['devices'])) != len(config['devices'])
            or any(not item.startswith('cuda:') or not item[5:].isdigit() for item in config['devices'])):
        raise ValueError('必须指定互不重复的 CUDA 设备')
    for key in ('commit_rows', 'candidate_token_budget', 'tokenizer_threads', 'max_input_tokens'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError('配置必须为正整数：' + key)
    for key in ('manifest', 'output_dir'):
        if not Path(config[key]).is_absolute():
            raise ValueError('配置必须使用绝对路径：' + key)
    if set(config['baseline']) != {'base', 'proof'}:
        raise ValueError('baseline 必须提供原始基座及初始化证明')
    return config
