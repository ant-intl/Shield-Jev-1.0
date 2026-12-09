"""General dual-routing trick: D_gold (verified supervised) vs D_replay (pure-KL anchor)."""
from __future__ import annotations

import math
from typing import Any

from .base import BatchContext, ShieldJevTrick, register_trick


@register_trick
class GeneralHardSpecialistTrick(ShieldJevTrick):
    name = "general_hard_specialist"
    category = "regularization"
    order = 40
    description = "Decouple D_gold hard-labeled general items (supervised CE+Brier + light KL) from D_replay pure-KL anchors."
    defaults = {
        "enabled": True,
        "general_supervised_weight": 0.0,
        "general_hard_supervised_weight": 0.9,
        "general_hard_threshold": 0.98,
        "general_hard_require_tag": True,
        "general_hard_kl_weight": 0.22,
        "general_hard_label_smoothing": 0.018,
        "general_hard_brier_weight": 0.25,
        "categorical_label_smoothing": 0.0,
    }
    repo_reference = "training/methods/shield_jev/tricks/general_specialist.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.general_supervised_weight = float(getattr(args, "general_supervised_weight", 1.0))
        if not math.isfinite(self.general_supervised_weight) or self.general_supervised_weight < 0:
            raise ValueError("general_supervised_weight must be finite and nonnegative")
        raw_ghsw = getattr(args, "general_hard_supervised_weight", None)
        self.general_hard_supervised_weight = None if raw_ghsw is None else float(raw_ghsw)
        self.general_hard_threshold = float(getattr(args, "general_hard_threshold", 0.98))
        self.general_hard_require_tag = bool(getattr(args, "general_hard_require_tag", False))
        if self.general_hard_supervised_weight is not None and (
            not math.isfinite(self.general_hard_supervised_weight) or self.general_hard_supervised_weight < 0
        ):
            raise ValueError("general_hard_supervised_weight must be finite and nonnegative")
        if not (0.5 <= self.general_hard_threshold <= 1.0):
            raise ValueError("general_hard_threshold must be in [0.5, 1.0]")
        raw_kl = getattr(args, "general_hard_kl_weight", None)
        self.general_hard_kl_weight = None if raw_kl is None else float(raw_kl)
        if self.general_hard_kl_weight is not None and (
            not math.isfinite(self.general_hard_kl_weight) or self.general_hard_kl_weight < 0
        ):
            raise ValueError("general_hard_kl_weight must be finite and nonnegative")
        self.general_hard_label_smoothing = float(getattr(args, "general_hard_label_smoothing", 0.0))
        if not (math.isfinite(self.general_hard_label_smoothing) and 0.0 <= self.general_hard_label_smoothing <= 0.2):
            raise ValueError("general_hard_label_smoothing must be in [0.0, 0.2]")
        raw_ghbw = getattr(args, "general_hard_brier_weight", None)
        self.general_hard_brier_weight = None if raw_ghbw is None else float(raw_ghbw)
        if self.general_hard_brier_weight is not None and (
            not math.isfinite(self.general_hard_brier_weight) or self.general_hard_brier_weight < 0.0
        ):
            raise ValueError("general_hard_brier_weight must be finite and nonnegative")

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--general-supervised-weight",
            type=float,
            default=1.0,
            help="Supervised CE+Brier weight on D_replay rows (0.0 uses pure frozen-reference KL)",
        )
        parser.add_argument(
            "--general-hard-supervised-weight",
            type=float,
            default=None,
            help="Supervised CE+Brier weight selectively on D_gold hard-labeled general rows",
        )
        parser.add_argument("--general-hard-threshold", type=float, default=0.98)
        parser.add_argument(
            "--general-hard-require-tag",
            action="store_true",
            help="Apply D_gold specialist weights only to rows tagged metadata.general_hard_supervised=True",
        )
        parser.add_argument(
            "--general-hard-kl-weight",
            type=float,
            default=None,
            help="Reduced frozen-reference KL weight on D_gold rows",
        )
        parser.add_argument(
            "--general-hard-label-smoothing",
            type=float,
            default=0.0,
            help="Optional target label smoothing on D_gold rows (e.g., 0.018 at 9B, 0.0 at 27B)",
        )
        parser.add_argument(
            "--general-hard-brier-weight",
            type=float,
            default=None,
            help="Dedicated Brier weight on D_gold rows (e.g., 0.25 at 9B, 0.12 at 27B); unset uses brier_weight",
        )

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        if not math.isfinite(args.general_supervised_weight) or args.general_supervised_weight < 0:
            error_fn("general_supervised_weight must be finite and nonnegative")
        if args.general_hard_supervised_weight is not None and (
            not math.isfinite(args.general_hard_supervised_weight) or args.general_hard_supervised_weight < 0
        ):
            error_fn("general_hard_supervised_weight must be finite and nonnegative")
        if not math.isfinite(args.general_hard_threshold) or not (0.5 <= args.general_hard_threshold <= 1.0):
            error_fn("general_hard_threshold must be in [0.5, 1.0]")
        if args.general_hard_kl_weight is not None and (
            not math.isfinite(args.general_hard_kl_weight) or args.general_hard_kl_weight < 0
        ):
            error_fn("general_hard_kl_weight must be finite and nonnegative")
        if not math.isfinite(args.general_hard_label_smoothing) or not (0.0 <= args.general_hard_label_smoothing <= 0.2):
            error_fn("general_hard_label_smoothing must be in [0.0, 0.2]")
        if args.general_hard_brier_weight is not None and (
            not math.isfinite(args.general_hard_brier_weight) or args.general_hard_brier_weight < 0.0
        ):
            error_fn("general_hard_brier_weight must be finite and nonnegative")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        if not config.get("enabled"):
            return {
                "general_supervised_weight": 1.0,
                "general_hard_supervised_weight": None,
                "general_hard_kl_weight": None,
                "general_hard_label_smoothing": 0.0,
                "general_hard_brier_weight": None,
                "general_hard_require_tag": False,
            }
        out: dict[str, Any] = {
            "general_supervised_weight": float(config.get("general_supervised_weight", 0.0)),
            "general_hard_supervised_weight": float(config.get("general_hard_supervised_weight", 0.9)),
            "general_hard_threshold": float(config.get("general_hard_threshold", 0.98)),
            "general_hard_require_tag": bool(config.get("general_hard_require_tag", True)),
            "general_hard_label_smoothing": float(config.get("general_hard_label_smoothing", 0.0)),
            "categorical_label_smoothing": float(config.get("categorical_label_smoothing", 0.0)),
        }
        if config.get("general_hard_kl_weight") is not None:
            out["general_hard_kl_weight"] = float(config["general_hard_kl_weight"])
        if config.get("general_hard_brier_weight") is not None:
            out["general_hard_brier_weight"] = float(config["general_hard_brier_weight"])
        return out

    @classmethod
    def is_enabled(cls, args) -> bool:
        return bool(
            float(getattr(args, "general_supervised_weight", 1.0)) != 1.0
            or getattr(args, "general_hard_supervised_weight", None) is not None
            or getattr(args, "general_hard_kl_weight", None) is not None
            or float(getattr(args, "general_hard_label_smoothing", 0.0)) > 0.0
            or getattr(args, "general_hard_brier_weight", None) is not None
            or bool(getattr(args, "general_hard_require_tag", False))
        )

    def configure_model_metadata(self, method, model) -> None:
        model.distillation_config["general_supervised_weight"] = self.general_supervised_weight
        if self.general_hard_label_smoothing > 0.0:
            model.distillation_config["general_hard_label_smoothing"] = self.general_hard_label_smoothing
        if self.general_hard_brier_weight is not None:
            model.distillation_config["general_hard_brier_weight"] = self.general_hard_brier_weight

    def before_forward(self, ctx: BatchContext) -> None:
        general = ctx.ensure_general_indices(required=False)
        for index in general:
            row = ctx.rows[index]
            w_sup = self.general_supervised_weight
            eval_row = row
            if row["kind"] != "multi-choice":
                tgt = row["target"]
                best_v = max(float(x) for x in tgt)
                tag_ok = (not self.general_hard_require_tag) or bool(
                    (row.get("metadata") or {}).get("general_hard_supervised", False)
                )
                if best_v >= self.general_hard_threshold and tag_ok:
                    ctx.hard_general_indices.add(index)
                    if self.general_hard_supervised_weight is not None:
                        w_sup = self.general_hard_supervised_weight
                    if self.general_hard_kl_weight is not None:
                        ctx.row_kl_weights[index] = self.general_hard_kl_weight
                    best_i = max(range(len(tgt)), key=lambda idx_t: float(tgt[idx_t]))
                    if self.general_hard_label_smoothing > 0.0 and len(tgt) >= 2:
                        eps = self.general_hard_label_smoothing
                        base_val = eps / float(len(tgt))
                        smoothed = [
                            (1.0 - eps + base_val) if idx_t == best_i else base_val
                            for idx_t in range(len(tgt))
                        ]
                        eval_row = {**row, "target": smoothed}
                    elif best_v < 0.999999:
                        eval_row = {**row, "target": [1 if idx_t == best_i else 0 for idx_t in range(len(tgt))]}
                    if self.general_hard_brier_weight is not None:
                        eval_row = {**eval_row, "_brier_weight_override": self.general_hard_brier_weight}
            ctx.row_sup_weights[index] = w_sup
            ctx.eval_rows[index] = eval_row

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        opt = sections["optimization"]
        if self.general_supervised_weight != 1.0:
            opt["general_supervised_weight"] = self.general_supervised_weight
        if self.general_hard_supervised_weight is not None:
            opt["general_hard_supervised_weight"] = self.general_hard_supervised_weight
            opt["general_hard_threshold"] = self.general_hard_threshold
        if self.general_hard_kl_weight is not None:
            opt["general_hard_kl_weight"] = self.general_hard_kl_weight
        if self.general_hard_label_smoothing > 0.0:
            opt["general_hard_label_smoothing"] = self.general_hard_label_smoothing
        if self.general_hard_brier_weight is not None:
            opt["general_hard_brier_weight"] = self.general_hard_brier_weight
        if self.general_hard_require_tag:
            opt["general_hard_require_tag"] = True
