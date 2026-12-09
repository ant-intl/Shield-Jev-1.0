"""Uniform plugin registry shared across all 6 stages of jev_pipeline."""


from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable

STAGES = (
    'mining',
    'synthesis',
    'quality',
    'mixture',
    'augmentation',
    'training',
    'evaluation',
)


@dataclass(frozen=True)
class PluginSpec:
    stage: str
    name: str
    description: str
    describe: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    validate: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    run: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


_REGISTRY: dict[str, dict[str, PluginSpec]] = {stage: {} for stage in STAGES}
_DISCOVERED = False


def register_plugin(spec: PluginSpec) -> PluginSpec:
    if spec.stage not in _REGISTRY:
        raise ValueError(f'Unknown pipeline stage {spec.stage!r}; expected one of {STAGES}')
    if not spec.name or not isinstance(spec.name, str):
        raise ValueError('Plugin name must be a non-empty string')
    bucket = _REGISTRY[spec.stage]
    if spec.name in bucket:
        raise ValueError(f'Plugin already registered: {spec.stage}/{spec.name}')
    bucket[spec.name] = spec
    return spec


def ensure_plugins_loaded() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    # Import built-in stage packages so they register their plugins cleanly.
    from .stages import augmentation, evaluation, mining, mixture, quality, synthesis, training  # noqa: F401
    _DISCOVERED = True


def get_plugin(stage: str, name: str) -> PluginSpec:
    ensure_plugins_loaded()
    if stage not in _REGISTRY:
        raise ValueError(f'Unknown pipeline stage {stage!r}; expected one of {STAGES}')
    bucket = _REGISTRY[stage]
    if name not in bucket:
        raise ValueError(f'Unknown plugin {stage}/{name!r}; available: {sorted(bucket)}')
    return bucket[name]


def list_plugins(stage: str | None = None) -> dict[str, list[dict[str, str]]]:
    ensure_plugins_loaded()
    target_stages = (stage,) if stage is not None else STAGES
    result: dict[str, list[dict[str, str]]] = {}
    for st in target_stages:
        if st not in _REGISTRY:
            raise ValueError(f'Unknown pipeline stage {st!r}; expected one of {STAGES}')
        result[st] = [
            {'name': spec.name, 'description': spec.description}
            for spec in (_REGISTRY[st][k] for k in sorted(_REGISTRY[st]))
        ]
    return result
