"""Pipeline configuration loading, normalization, and provenance hashing."""


from __future__ import annotations
import json
from pathlib import Path
from typing import Any

from ..registry import STAGES
from .records import canonical_digest

PIPELINE_PROTOCOL = 'jev-pipeline-v1'


def load_pipeline_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve(strict=True)
    raw = json.loads(config_path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'Pipeline config must be a JSON object: {config_path}')
    if raw.get('protocol') != PIPELINE_PROTOCOL:
        raise ValueError(f'Unsupported protocol {raw.get("protocol")!r}; expected {PIPELINE_PROTOCOL!r}')
    run_name = raw.get('run_name')
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError('Pipeline config requires non-empty run_name')
    workspace = raw.get('workspace')
    if not isinstance(workspace, dict) or not isinstance(workspace.get('experiment_dir'), str):
        raise ValueError('Pipeline config requires workspace.experiment_dir')
    stages = raw.get('stages')
    if not isinstance(stages, dict) or not stages:
        raise ValueError('Pipeline config requires non-empty stages dict')
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f'Unknown stage(s) in config: {sorted(unknown)}; valid: {STAGES}')

    for stage_name, steps in stages.items():
        if not isinstance(steps, list):
            raise ValueError(f'stages.{stage_name} must be a list of plugin step objects')
        for idx, step in enumerate(steps):
            if not isinstance(step, dict) or not isinstance(step.get('plugin'), str) or not step['plugin'].strip():
                raise ValueError(f'stages.{stage_name}[{idx}] requires non-empty string field "plugin"')
            if 'params' in step and not isinstance(step['params'], dict):
                raise ValueError(f'stages.{stage_name}[{idx}].params must be a dict')

    raw['_config_path'] = str(config_path)
    raw['_config_sha256'] = canonical_digest({k: v for k, v in raw.items() if not k.startswith('_')})
    return raw
