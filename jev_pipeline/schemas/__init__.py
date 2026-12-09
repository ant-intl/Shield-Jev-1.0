"""Schemas and contracts for jev_pipeline v1 (text-first, v2 vision-ready)."""


from __future__ import annotations
from .records import (
    DECISION_KINDS,
    MODALITIES,
    QUADRANTS,
    SOURCE_TIERS,
    build_metadata,
    build_quality_annotation,
    ensure_v1_record,
    validate_quality_annotation,
)
from .taxonomy import DOMAINS, GRC_DOMAINS, TASK_15, load_unified_taxonomy

__all__ = [
    'DECISION_KINDS',
    'DOMAINS',
    'GRC_DOMAINS',
    'MODALITIES',
    'QUADRANTS',
    'SOURCE_TIERS',
    'TASK_15',
    'build_metadata',
    'build_quality_annotation',
    'ensure_v1_record',
    'load_unified_taxonomy',
    'validate_quality_annotation',
]
