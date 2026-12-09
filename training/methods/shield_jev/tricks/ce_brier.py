"""Eq. (1): CE + Brier proper scoring rule loss for categorical decisions."""
from __future__ import annotations

import math
from typing import Any

from ..distillation import is_general_replay
from .base import ShieldJevTrick, register_trick


def _validate_target_distribution(z, y) -> None:
    import torch

    if z.shape != y.shape or not torch.isfinite(y).all():
        raise ValueError("Invalid target")
    if (y < 0).any() or not torch.isclose(y.sum(), y.new_tensor(1.0), atol=1e-5):
        raise ValueError("Expected target distribution")


def _categorical_ce_brier(z, row: dict[str, Any], *, brier_weight: float, label_smoothing: float):
    from torch.nn import functional as F

    z = z.float()
    y = z.new_tensor(row["target"])
    _validate_target_distribution(z, y)
    if label_smoothing > 0.0 and z.numel() >= 2 and float(y.max().item()) > 0.999:
        y = (1.0 - label_smoothing) * y + (label_smoothing / float(z.numel()))
    return -(y * F.log_softmax(z, -1)).sum() + brier_weight * (z.softmax(-1) - y).square().sum()


def _multichoice_ce_brier(z, row: dict[str, Any], *, brier_weight: float, label_smoothing: float):
    from torch.nn import functional as F

    z = z.float()
    y = z.new_tensor(row["target"])
    if z.shape != y.shape or not ((y == 0) | (y == 1)).all():
        raise ValueError("Expected multi-hot target")
    return F.binary_cross_entropy_with_logits(z, y) + brier_weight * (z.sigmoid() - y).square().sum()


_BASE_LOSS_BY_KIND = {
    "multi-choice": _multichoice_ce_brier,
    "choice": _categorical_ce_brier,
    "noul": _categorical_ce_brier,
    "score": _categorical_ce_brier,
}


@register_trick
class CEBrierTrick(ShieldJevTrick):
    name = "ce_brier"
    category = "loss"
    order = 90
    description = "Eq. (1): Proper scoring rule CE + Brier loss for calibrated categorical probabilities."
    defaults = {
        "enabled": True,
        "brier_weight": 1.0,
    }
    repo_reference = "training/methods/shield_jev/tricks/ce_brier.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        if getattr(args, "brier_weight", None) is None:
            raise ValueError("brier_weight must be explicitly configured")
        self.brier_weight = float(args.brier_weight)
        if not math.isfinite(self.brier_weight) or self.brier_weight < 0:
            raise ValueError("brier_weight must be finite and nonnegative")
        self.categorical_label_smoothing = float(getattr(args, "categorical_label_smoothing", 0.0))
        if not (math.isfinite(self.categorical_label_smoothing) and 0.0 <= self.categorical_label_smoothing <= 0.2):
            raise ValueError("categorical_label_smoothing must be in [0.0, 0.2]")

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--categorical-label-smoothing",
            type=float,
            default=0.0,
            help="Optional label smoothing on ordinary non-general one-hot categorical targets",
        )

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        if args.brier_weight is None:
            error_fn("brier_weight must be explicitly configured")
        if not math.isfinite(args.brier_weight) or args.brier_weight < 0:
            error_fn("brier_weight must be finite and nonnegative")
        if not math.isfinite(args.categorical_label_smoothing) or not (0.0 <= args.categorical_label_smoothing <= 0.2):
            error_fn("categorical_label_smoothing must be between 0.0 and 0.2")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "brier_weight": float(config.get("brier_weight", 1.0)) if config.get("enabled") else 0.0,
        }
        if "categorical_label_smoothing" in config:
            out["categorical_label_smoothing"] = float(config["categorical_label_smoothing"])
        return out

    @classmethod
    def is_enabled(cls, args) -> bool:
        return True

    def configure_model_metadata(self, method, model) -> None:
        model.abstention_config["brier_weight"] = self.brier_weight

    def compute_row_loss(self, logits, row: dict[str, Any]):
        from .paired_refusal import abstention_info

        kind = row["kind"]
        loss_fn = _BASE_LOSS_BY_KIND.get(kind)
        if loss_fn is None:
            raise ValueError(f"Unsupported decision kind: {kind!r}")
        row_brier = row.get("_brier_weight_override")
        effective_brier = self.brier_weight if row_brier is None else float(row_brier)
        apply_smooth = (
            self.categorical_label_smoothing > 0.0
            and abstention_info(row) is None
            and not is_general_replay(row, required=False)
        )
        return loss_fn(
            logits,
            row,
            brier_weight=effective_brier,
            label_smoothing=self.categorical_label_smoothing if apply_smooth else 0.0,
        )

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        if self.categorical_label_smoothing > 0.0:
            sections["optimization"]["categorical_label_smoothing"] = self.categorical_label_smoothing
