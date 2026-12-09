"""Thin adapters bridging jev_pipeline to repo core/augmentation/tricks."""


from __future__ import annotations
from pathlib import Path
from typing import Any


def validate_core_record(row: dict[str, Any], *, location: str = 'record') -> dict[str, Any]:
    """Cross-validate against core.records.validate_record when repo core is importable (Python 3.10+)."""
    try:
        from core.records import validate_record
    except (ImportError, TypeError):
        return row
    return validate_record(row, location=location)


def delegated_augmentation(config_path: str | Path, *, prepare: bool) -> dict[str, Any]:
    """Delegate an augmentation.json recipe to training.data.augmentation."""
    from training.data import augmentation as repo_aug

    return repo_aug.run(Path(config_path), prepare=prepare)


def delegated_shield_jev_trick_registry():
    """Return the unified Shield-Jev 1.0 training trick registry."""
    from training.methods.shield_jev.tricks import TRICK_REGISTRY

    return TRICK_REGISTRY
