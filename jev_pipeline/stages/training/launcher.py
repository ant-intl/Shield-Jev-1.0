"""Training stage planner & launcher plugin bridging resolved tricks to repo trainers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...io_utils import write_json_atomic
from ...registry import PluginSpec, register_plugin
from .tricks import TRICK_SLOTS, resolve_tricks, translate_tricks_for_shield_jev


def _describe(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        'trainer_module': params.get('trainer_module', 'training.trainers.mixture.train'),
        'base_model': params.get('base_model'),
        'schedule_manifest': params.get('schedule_manifest'),
        'tricks': resolve_tricks(params.get('tricks')),
        'available_trick_slots': sorted(TRICK_SLOTS),
    }


def _validate(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if not params.get('base_model'):
        raise ValueError('training/plan_and_launch requires base_model')
    if not params.get('output_dir'):
        raise ValueError('training/plan_and_launch requires output_dir')
    resolved = resolve_tricks(params.get('tricks'))
    trainer_module = str(params.get('trainer_module', 'training.trainers.mixture.train'))
    if trainer_module == 'training.trainers.shield_jev.train':
        translate_tricks_for_shield_jev(params.get('tricks'), resolved)
    enabled = [k for k, v in resolved.items() if v.get('enabled')]
    return {'valid': True, 'enabled_tricks': enabled}


def _build_shield_jev_flat_recipe(
    params: dict[str, Any],
    resolved: dict[str, dict[str, Any]],
    *,
    schedule_manifest: str | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Emit a flat JSON recipe directly consumable by `training.trainers.shield_jev.train --config`."""
    budget = params.get('budget') or {}
    recipe: dict[str, Any] = {
        'method': 'shield_jev',
        'execution': 'ddp',
        'model': params['base_model'],
        'revision': str(params.get('revision', 'main')),
        'train_data': [schedule_manifest] if schedule_manifest else list(params.get('train_data') or []),
        'output': str(params.get('run_output_dir') or (out_dir / 'run')),
        'checkpoint_dir': str(params.get('checkpoint_dir') or (Path(params.get('run_output_dir') or (out_dir / 'run')) / 'training-checkpoints')),
        'steps': int(budget.get('steps', 4000)),
        'train_rows': int(budget.get('train_rows', -1)),
        'train_batch_size': int(budget.get('train_batch_size', 2)),
        'accumulation': int(budget.get('accumulation', 4)),
        'max_length': int(budget.get('max_length', 16384)),
        'shuffle': bool(budget.get('shuffle', False)),
        'seed': int(budget.get('seed', 42)),
        'calibration_rows': int(budget.get('calibration_rows', 0)),
        'validate_every': int(budget.get('validate_every', 250)),
        'validation_rows': int(budget.get('validation_rows', -1)),
        'validation_batch_size': int(budget.get('validation_batch_size', 2)),
        'valid_before_train': bool(budget.get('valid_before_train', False)),
        'checkpoint_every': int(budget.get('checkpoint_every', 1000)),
        'first_checkpoint_step': int(budget.get('first_checkpoint_step', 250)),
        'inference_checkpoint_every': int(budget.get('inference_checkpoint_every', 500)),
        'activation_checkpoint_tokens': int(budget.get('activation_checkpoint_tokens', 0)),
    }
    if budget.get('batch_assignment') is not None:
        recipe['batch_assignment'] = str(budget['batch_assignment'])
    for int_key in ('length_window_updates', 'planned_max_batch_size', 'batch_token_budget'):
        if budget.get(int_key) is not None:
            recipe[int_key] = int(budget[int_key])
    for float_key in ('max_padding_ratio', 'attention_cost_scale'):
        if budget.get(float_key) is not None:
            recipe[float_key] = float(budget[float_key])

    for opt_key in ('model_source', 'init_checkpoint', 'reference_predictions', 'local_data_cache', 'checkpoint_dir'):
        if params.get(opt_key):
            recipe[opt_key] = params[opt_key]
    if params.get('valid_data'):
        recipe['valid_data'] = list(params['valid_data'])

    recipe.update(translate_tricks_for_shield_jev(params.get('tricks'), resolved))

    extra = params.get('shield_jev_overrides') or {}
    if isinstance(extra, dict):
        recipe.update(extra)
    return recipe


def _run(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    _validate(params, ctx)
    out_dir = Path(params['output_dir'])
    resolved = resolve_tricks(params.get('tricks'))
    trainer_module = str(params.get('trainer_module', 'training.trainers.mixture.train'))
    nproc = int(params.get('nproc_per_node', 1))

    schedule_manifest = params.get('schedule_manifest')
    if not schedule_manifest:
        for st in ('augmentation', 'mixture'):
            st_out = ctx.get('stage_outputs', {}).get(st) or {}
            if st_out:
                last_payload = list(st_out.values())[-1]
                if isinstance(last_payload, dict):
                    if last_payload.get('manifest_path'):
                        schedule_manifest = str(last_payload['manifest_path'])
                        break
                    if last_payload.get('output', {}).get('path'):
                        schedule_manifest = str(Path(last_payload['output']['path']).with_name('manifest.json'))
                        break

    training_backend = str(params.get('training_backend', 'gloo')).strip().lower()
    if training_backend not in ('gloo', 'nccl'):
        raise ValueError(f"training_backend must be 'gloo' or 'nccl', got {training_backend!r}")
    gloo_ifname = str(params.get('gloo_socket_ifname', 'lo')).strip()
    dist_env = {
        'SHIELD_JEV_TRAINING_BACKEND': training_backend,
        'GLOO_SOCKET_IFNAME': gloo_ifname,
    }
    env_prefix = ' '.join(f'{k}={v}' for k, v in dist_env.items() if v)
    launcher_bin = f'{env_prefix} python -m torch.distributed.run' if env_prefix else 'python -m torch.distributed.run'

    shield_jev_recipe_path: str | None = None
    if trainer_module == 'training.trainers.shield_jev.train':
        flat_recipe = _build_shield_jev_flat_recipe(
            params,
            resolved,
            schedule_manifest=schedule_manifest,
            out_dir=out_dir,
        )
        recipe_file = write_json_atomic(out_dir / 'shield_jev_recipe.json', flat_recipe)
        shield_jev_recipe_path = str(recipe_file)
        launch_command = (
            f'{launcher_bin} --standalone --nproc-per-node={nproc} '
            f'-m {trainer_module} --config {recipe_file}'
        )
    else:
        launch_command = (
            f'{launcher_bin} --standalone --nproc-per-node={nproc} '
            f'-m {trainer_module} --config {out_dir / "training_plan.json"}'
            + (f' --data {schedule_manifest}' if schedule_manifest else '')
        )

    plan = {
        'protocol': 'jev-training-plan-v1',
        'run_name': ctx.get('run_name'),
        'trainer_module': trainer_module,
        'base_model': params['base_model'],
        'schedule_manifest': schedule_manifest,
        'shield_jev_recipe_path': shield_jev_recipe_path,
        'budget': params.get('budget') or {'steps': 1024, 'global_batch': 64, 'max_length': 8192},
        'distributed_env': dist_env,
        'tricks': resolved,
        'enabled_tricks': [k for k, v in resolved.items() if v.get('enabled')],
        'launch_command': launch_command,
    }
    plan_path = write_json_atomic(out_dir / 'training_plan.json', plan)
    return {
        'plugin': 'training/plan_and_launch',
        'plan_path': str(plan_path),
        'shield_jev_recipe_path': shield_jev_recipe_path,
        'enabled_tricks': plan['enabled_tricks'],
        'schedule_manifest': schedule_manifest,
        'launch_command': plan['launch_command'],
    }


register_plugin(
    PluginSpec(
        stage='training',
        name='plan_and_launch',
        description='Resolves pluggable training trick slots and emits reproducible training_plan.json + launch cmd.',
        describe=_describe,
        validate=_validate,
        run=_run,
    )
)
