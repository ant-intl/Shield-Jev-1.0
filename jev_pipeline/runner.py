"""Declarative end-to-end pluggable pipeline runner with stage-level checkpointing."""


from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .registry import STAGES, get_plugin
from .schemas.config import load_pipeline_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _select_stages(
    configured_stages: dict[str, list[dict[str, Any]]],
    *,
    from_stage: str | None = None,
    to_stage: str | None = None,
    only_stage: str | None = None,
) -> list[str]:
    if only_stage is not None:
        if only_stage not in STAGES:
            raise ValueError(f'Unknown --only-stage {only_stage!r}')
        return [only_stage] if only_stage in configured_stages else []

    start = STAGES.index(from_stage) if from_stage is not None else 0
    end = STAGES.index(to_stage) if to_stage is not None else len(STAGES) - 1
    if start > end:
        raise ValueError(f'--from-stage {from_stage!r} comes after --to-stage {to_stage!r}')
    return [st for st in STAGES[start : end + 1] if st in configured_stages]


def _load_existing_receipt(receipt_path: Path) -> dict[str, Any]:
    if receipt_path.is_file():
        return json.loads(receipt_path.read_text(encoding='utf-8'))
    return {'stages': {}}


def execute_pipeline(
    config_path: str | Path,
    *,
    action: str = 'describe',
    from_stage: str | None = None,
    to_stage: str | None = None,
    only_stage: str | None = None,
) -> dict[str, Any]:
    if action not in ('describe', 'validate', 'run'):
        raise ValueError(f'Unsupported action {action!r}')

    config = load_pipeline_config(config_path)
    selected = _select_stages(
        config['stages'],
        from_stage=from_stage,
        to_stage=to_stage,
        only_stage=only_stage,
    )

    exp_dir = Path(config['workspace']['experiment_dir']).expanduser()
    receipt_path = exp_dir / 'pipeline_receipt.json'
    prior = _load_existing_receipt(receipt_path)

    context: dict[str, Any] = {
        'run_name': config['run_name'],
        'config_path': config['_config_path'],
        'config_sha256': config['_config_sha256'],
        'workspace': config['workspace'],
        'modality_scope': config.get('modality_scope', 'text'),
        'llm_api': config.get('llm_api', {}),
        'stage_outputs': dict(prior.get('stages', {})),
    }

    report: dict[str, Any] = {
        'protocol': config['protocol'],
        'run_name': config['run_name'],
        'action': action,
        'config_sha256': config['_config_sha256'],
        'selected_stages': selected,
        'timestamp_utc': _utc_now(),
        'stages': {},
    }

    if action == 'run':
        exp_dir.mkdir(parents=True, exist_ok=True)
        # Save frozen config copy without internal underscore keys.
        frozen_cfg = {k: v for k, v in config.items() if not k.startswith('_')}
        (exp_dir / 'pipeline_config.frozen.json').write_text(
            json.dumps(frozen_cfg, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )

    for stage_name in selected:
        step_results: list[dict[str, Any]] = []
        for idx, step in enumerate(config['stages'][stage_name]):
            if step.get('enabled', True) is False:
                step_results.append({
                    'index': idx,
                    'id': step.get('id', f'{stage_name}_{idx}'),
                    'plugin': step['plugin'],
                    'status': 'skipped',
                })
                continue

            plugin = get_plugin(stage_name, step['plugin'])
            params = dict(step.get('params', {}))
            step_id = step.get('id', f'{stage_name}_{idx}_{plugin.name}')
            step_ctx = {**context, 'stage': stage_name, 'step_id': step_id}

            if action == 'describe':
                payload = plugin.describe(params, step_ctx)
            elif action == 'validate':
                payload = plugin.validate(params, step_ctx)
            else:
                payload = plugin.run(params, step_ctx)

            record = {
                'index': idx,
                'id': step_id,
                'plugin': plugin.name,
                'status': 'ok',
                'result': payload,
            }
            step_results.append(record)
            context['stage_outputs'].setdefault(stage_name, {})[step_id] = payload

        report['stages'][stage_name] = step_results

    if action == 'run':
        merged_receipt = {
            'protocol': config['protocol'],
            'run_name': config['run_name'],
            'config_sha256': config['_config_sha256'],
            'updated_utc': _utc_now(),
            'stages': context['stage_outputs'],
            'last_run': report,
        }
        receipt_path.write_text(
            json.dumps(merged_receipt, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        report['receipt_path'] = str(receipt_path)

    return report
