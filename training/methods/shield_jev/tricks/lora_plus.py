"""LoRA+ asymmetric learning rate trick (higher learning rate for LoRA B matrices).

Reference: Hayou et al., "LoRA+: Efficient Low Rank Adaptation of Large Models" (ICML 2024).
Assigns trainable `.lora_B.` parameters to a dedicated cosine AdamW parameter group
with `lr = args.lr * lora_plus_lr_ratio` while keeping `.lora_A.` in the base backbone
group at `args.lr` with identical decoupled weight decay.
"""
from __future__ import annotations

import math
from typing import Any

from .base import ShieldJevTrick, register_trick


def _is_lora_b_param(name: str) -> bool:
    return ".lora_B." in name or name.startswith("lora_B.") or name.endswith(".lora_B.weight")


@register_trick
class LoRAPlusTrick(ShieldJevTrick):
    name = "lora_plus"
    category = "optimization"
    order = 65
    description = "LoRA+ asymmetric LR scaling: assigns trainable LoRA B matrices lr = args.lr * lora_plus_lr_ratio."
    defaults = {
        "enabled": False,
        "lora_plus_lr_ratio": 1.0,
    }
    repo_reference = "training/methods/shield_jev/tricks/lora_plus.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.lora_plus_lr_ratio = float(getattr(args, "lora_plus_lr_ratio", 1.0))
        if not math.isfinite(self.lora_plus_lr_ratio) or self.lora_plus_lr_ratio <= 0.0:
            raise ValueError("lora_plus_lr_ratio must be finite and positive")

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--lora-plus-lr-ratio",
            type=float,
            default=1.0,
            help="LoRA+ LR multiplier for trainable .lora_B. matrices relative to --lr (1.0 disables)",
        )

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        ratio = getattr(args, "lora_plus_lr_ratio", 1.0)
        if not math.isfinite(ratio) or ratio <= 0.0:
            error_fn("lora_plus_lr_ratio must be finite and positive")
        if ratio != 1.0 and (getattr(args, "lora_rank", 0) or 0) <= 0:
            error_fn("lora_plus_lr_ratio != 1.0 requires a positive lora_rank")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        if not config.get("enabled"):
            return {"lora_plus_lr_ratio": 1.0}
        ratio = float(config.get("lora_plus_lr_ratio", 4.0))
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(f"lora_plus_lr_ratio must be finite and positive, got {ratio!r}")
        return {"lora_plus_lr_ratio": ratio}

    @classmethod
    def is_enabled(cls, args) -> bool:
        ratio = float(getattr(args, "lora_plus_lr_ratio", 1.0))
        return math.isfinite(ratio) and ratio != 1.0

    def param_groups(self, model, args) -> list[dict[str, Any]]:
        lora_b_params = [
            param
            for name, param in model.named_parameters()
            if param.requires_grad and _is_lora_b_param(name)
        ]
        if not lora_b_params:
            raise ValueError(
                "LoRA+ is enabled (lora_plus_lr_ratio != 1.0) but no trainable .lora_B. parameters were found"
            )
        lora_wd = float(getattr(args, "lora_weight_decay", 0.0))
        return [
            {
                "params": lora_b_params,
                "lr": float(args.lr) * self.lora_plus_lr_ratio,
                "weight_decay": lora_wd,
                "schedule": "cosine",
            }
        ]

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        sections["optimization"]["lora_plus_lr_ratio"] = self.lora_plus_lr_ratio
