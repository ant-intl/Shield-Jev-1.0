"""Thin adapters bridging jev_pipeline to repo core/augmentation/tricks."""


from __future__ import annotations
from .repo_bridge import (
    delegated_augmentation,
    delegated_riskjev_trick_registry,
    validate_core_record,
)

__all__ = [
    'delegated_augmentation',
    'delegated_riskjev_trick_registry',
    'validate_core_record',
]
