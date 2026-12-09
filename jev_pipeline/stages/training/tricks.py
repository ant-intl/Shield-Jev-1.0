"""Declarative CMDA training-time trick slot registry backed by Shield-Jev 1.0's TRICK_REGISTRY."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ...adapters.repo_bridge import delegated_shield_jev_trick_registry


@dataclass(frozen=True)
class TrickSlot:
    name: str
    category: str
    description: str
    defaults: dict[str, Any]
    repo_reference: str
    shield_jev_translator: Callable[[dict[str, Any]], dict[str, Any]] | None = None


def _translate_param_group_lrs(cfg: dict[str, Any]) -> dict[str, Any]:
    return {"lr": float(cfg.get("lr", 3.8e-6))}


def _build_trick_slots() -> dict[str, TrickSlot]:
    slots: dict[str, TrickSlot] = {}
    registry = delegated_shield_jev_trick_registry()
    for trick_cls in registry.all():
        slots[trick_cls.name] = TrickSlot(
            name=trick_cls.name,
            category=trick_cls.category,
            description=trick_cls.description,
            defaults=dict(trick_cls.defaults),
            repo_reference=trick_cls.repo_reference,
            shield_jev_translator=trick_cls.from_pipeline_config,
        )
    slots["param_group_lrs"] = TrickSlot(
        name="param_group_lrs",
        category="optimization",
        description="Backbone LoRA peak learning rate (readout scalar LR is configured in mc_stats_readout).",
        defaults={"enabled": True, "lr": 3.8e-6},
        repo_reference="training/methods/shield_jev/method.py",
        shield_jev_translator=_translate_param_group_lrs,
    )
    return slots


TRICK_SLOTS: dict[str, TrickSlot] = _build_trick_slots()


def resolve_tricks(configured: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    configured = configured or {}
    unknown = set(configured) - set(TRICK_SLOTS)
    if unknown:
        raise ValueError(f"Unknown training trick(s): {sorted(unknown)}; valid slots: {sorted(TRICK_SLOTS)}")
    resolved: dict[str, dict[str, Any]] = {}
    for name, slot in TRICK_SLOTS.items():
        override = configured.get(name) or {}
        if not isinstance(override, dict):
            raise ValueError(f"tricks.{name} must be a dict")
        resolved[name] = {**slot.defaults, **override}
    return resolved


def translate_tricks_for_shield_jev(
    configured: dict[str, Any] | None,
    resolved: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Translate resolved pipeline tricks into flat fields for training.trainers.shield_jev.train."""
    configured = configured or {}
    flat: dict[str, Any] = {}
    for name, slot in TRICK_SLOTS.items():
        if slot.shield_jev_translator is None:
            continue
        flat.update(slot.shield_jev_translator(resolved[name]))
    return flat
