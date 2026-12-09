"""Unified CMDA training trick registry for Shield-Jev / Shield-Jev 1.0.

Registers only the eight paper-aligned CMDA components used by Shield-Jev-1.0-9B
(arm23) and Shield-Jev-1.0-27B (arm26):
  - ce_brier: Eq. (1) categorical CE + Brier scoring rule
  - component_loss_control: GRC C1-smooth outlier tail damping & component weights
  - selective_kl_replay: frozen-reference forward KL on D_replay
  - general_hard_specialist: D_gold vs D_replay dual routing (with Brier & smoothing)
  - mc_stats_readout: Eq. (2) 5-scalar monotonic multi-select readout & Eq. (3) loss
  - paired_refusal_contrast: Eq. (4) matched-pair counterfactual abstention
  - lora_plus: LoRA+ asymmetric learning rate scaling
  - lora_regularization: LoRA rank, decoupled weight decay, and warmup
"""
from __future__ import annotations

from .base import BatchContext, ShieldJevTrick, TRICK_REGISTRY, TrickRegistry, register_trick

from . import (  # noqa: F401
    ce_brier,
    component_loss_control,
    general_specialist,
    lora_plus,
    lora_regularization,
    mc_readout,
    paired_refusal,
    selective_kl,
)

__all__ = [
    "BatchContext",
    "ShieldJevTrick",
    "TRICK_REGISTRY",
    "TrickRegistry",
    "register_trick",
]
