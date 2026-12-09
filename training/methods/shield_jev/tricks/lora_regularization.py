"""LoRA adapter rank, decoupled weight decay, and warmup schedule trick."""
from __future__ import annotations

import math
from typing import Any

from .base import ShieldJevTrick, register_trick


@register_trick
class LoRARegularizationTrick(ShieldJevTrick):
    name = "lora_regularization"
    category = "optimization"
    order = 70
    description = "LoRA adapter rank, decoupled weight decay toward zero, and warmup schedule."
    defaults = {
        "enabled": True,
        "lora_rank": 24,
        "lora_weight_decay": 0.02,
        "warmup_fraction": 0.03,
    }
    repo_reference = "training/methods/shield_jev/tricks/lora_regularization.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.lora_weight_decay = float(getattr(args, "lora_weight_decay", 0.0))
        if not math.isfinite(self.lora_weight_decay) or self.lora_weight_decay < 0:
            raise ValueError("lora_weight_decay must be finite and nonnegative")
        self.warmup_fraction = float(getattr(args, "warmup_fraction", 0.03))
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in [0,1)")

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--lora-weight-decay",
            type=float,
            default=0.0,
            help="AdamW weight decay on LoRA adapter weights toward zero",
        )
        parser.add_argument("--warmup-fraction", type=float, default=0.03)

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        if args.lora_rank is None:
            error_fn("lora_rank must be explicitly configured")
        if args.lora_rank < 0:
            error_fn("lora_rank must be nonnegative (0 for Full-FT, >0 for LoRA)")
        if args.lora_rank == 0 and float(getattr(args, "general_kl_weight", 0.0)) > 0.0:
            error_fn("Frozen-reference general_kl_weight > 0 requires a positive LoRA rank")
        if not math.isfinite(args.lora_weight_decay) or args.lora_weight_decay < 0:
            error_fn("lora_weight_decay must be finite and nonnegative")
        if not math.isfinite(args.warmup_fraction) or not (0.0 <= args.warmup_fraction < 1.0):
            error_fn("warmup_fraction must be in [0, 1)")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        return {
            "lora_rank": int(config.get("lora_rank", 24)),
            "lora_weight_decay": float(config.get("lora_weight_decay", 0.02)) if config.get("enabled") else 0.0,
            "warmup_fraction": float(config.get("warmup_fraction", 0.03)),
        }

    @classmethod
    def is_enabled(cls, args) -> bool:
        return True

    def backbone_weight_decay(self) -> float | None:
        return self.lora_weight_decay

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        if self.lora_weight_decay > 0.0:
            sections["optimization"]["lora_weight_decay"] = self.lora_weight_decay
