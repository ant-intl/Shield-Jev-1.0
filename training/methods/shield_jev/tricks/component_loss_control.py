"""Per-component supervised loss scaling and C1-smooth outlier tail damping for Shield-Jev 1.0.

Runs at `order=85` (after `selective_kl_replay` at 35 and `paired_refusal_contrast` at 60)
so per-component scaling applies cleanly to the complete per-row supervised loss (including
any refusal penalties/pair contrast) while never altering frozen-reference KL losses.

Two independent controls:
1. `component_loss_weights`: JSON dict / mapping from `joint_component` (`grc`, `bridge_grc`,
   `multi`, `refusal`, `general`) to a positive float multiplier on `ctx.sup_losses[i]`.
2. `grc_loss_soft_cap`: optional threshold tau > 0 for ordinary non-refusal GRC rows
   (`joint_component in ("grc", "bridge_grc")`, `kind != "multi-choice"`, non-abstention).
   For l <= tau the loss is completely unchanged (preserving strict properness on clean
   samples); for l > tau, excess loss is C1-smoothly compressed as:
       tau + tau * log(1 + (l - tau) / tau)
   which has derivative 1 at l == tau and decays smoothly as 1 / (1 + (l - tau) / tau)
   to limit gradient distortion from mislabeled outliers.
"""
from __future__ import annotations

import json
import math
from typing import Any

from .base import BatchContext, ShieldJevTrick, register_trick

VALID_COMPONENTS = frozenset({"grc", "bridge_grc", "multi", "refusal", "general"})


def _parse_component_weights(raw: Any) -> dict[str, float]:
    if raw is None or raw == "" or raw == {}:
        return {}
    if isinstance(raw, str):
        parsed = json.loads(raw)
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise ValueError("component_loss_weights must be a JSON object or dict")
    if not isinstance(parsed, dict):
        raise ValueError("component_loss_weights must be a mapping from component name to float")
    out: dict[str, float] = {}
    for key, val in parsed.items():
        name = str(key)
        if name not in VALID_COMPONENTS:
            raise ValueError(
                f"Unknown component in component_loss_weights: {name!r}; valid: {sorted(VALID_COMPONENTS)}"
            )
        w = float(val)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"component_loss_weights[{name!r}] must be finite and nonnegative, got {val!r}")
        out[name] = w
    return out


def _row_component(row: dict[str, Any]) -> str:
    meta = row.get("metadata") or {}
    comp = meta.get("joint_component")
    if comp is None:
        comp = (meta.get("routing") or {}).get("joint_component")
    if comp is None:
        if row.get("kind") == "multi-choice":
            return "multi"
        if "shield_jev_abstention" in meta or "abstention_v6" in meta:
            return "refusal"
        return str(meta.get("training_family") or "grc")
    return str(comp)


def _is_ordinary_grc(row: dict[str, Any], comp: str) -> bool:
    if comp not in ("grc", "bridge_grc"):
        return False
    if row.get("kind") == "multi-choice":
        return False
    meta = row.get("metadata") or {}
    if "shield_jev_abstention" in meta or "abstention_v6" in meta:
        return False
    return True


@register_trick
class ComponentLossControlTrick(ShieldJevTrick):
    name = "component_loss_control"
    category = "loss"
    order = 85
    description = "Per-component supervised loss multipliers and C1-smooth outlier tail damping for ordinary GRC rows."
    defaults = {
        "enabled": False,
        "component_loss_weights": {},
        "grc_loss_soft_cap": 0.0,
    }
    repo_reference = "training/methods/shield_jev/tricks/component_loss_control.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.component_weights = _parse_component_weights(getattr(args, "component_loss_weights", None))
        self.grc_loss_soft_cap = float(getattr(args, "grc_loss_soft_cap", 0.0))
        if not math.isfinite(self.grc_loss_soft_cap) or self.grc_loss_soft_cap < 0.0:
            raise ValueError("grc_loss_soft_cap must be finite and nonnegative")

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--component-loss-weights",
            default=None,
            help="Optional JSON mapping of joint_component (grc,bridge_grc,multi,refusal,general) to supervised loss scale",
        )
        parser.add_argument(
            "--grc-loss-soft-cap",
            type=float,
            default=0.0,
            help="C1-smooth tail damping threshold tau on ordinary GRC row loss (l > tau -> tau + tau*log(1+(l-tau)/tau)); 0 disables",
        )

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        try:
            _parse_component_weights(getattr(args, "component_loss_weights", None))
        except (ValueError, json.JSONDecodeError) as exc:
            error_fn(str(exc))
        cap = getattr(args, "grc_loss_soft_cap", 0.0)
        if not math.isfinite(cap) or cap < 0.0:
            error_fn("grc_loss_soft_cap must be finite and nonnegative")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        if not config.get("enabled"):
            return {
                "component_loss_weights": None,
                "grc_loss_soft_cap": 0.0,
            }
        weights = _parse_component_weights(config.get("component_loss_weights"))
        cap = float(config.get("grc_loss_soft_cap", 0.0))
        if not math.isfinite(cap) or cap < 0.0:
            raise ValueError(f"grc_loss_soft_cap must be finite and nonnegative, got {cap!r}")
        return {
            "component_loss_weights": weights if weights else None,
            "grc_loss_soft_cap": cap,
        }

    @classmethod
    def is_enabled(cls, args) -> bool:
        raw_w = getattr(args, "component_loss_weights", None)
        has_weights = False
        if raw_w:
            parsed = _parse_component_weights(raw_w)
            has_weights = any(v != 1.0 for v in parsed.values())
        return bool(has_weights or float(getattr(args, "grc_loss_soft_cap", 0.0)) > 0.0)

    def after_row_losses(self, ctx: BatchContext) -> None:
        import torch

        tau = self.grc_loss_soft_cap
        for idx, row in enumerate(ctx.rows):
            comp = _row_component(row)
            loss_val = ctx.sup_losses[idx]
            if tau > 0.0 and _is_ordinary_grc(row, comp):
                # Branchless C1-smooth damping without GPU->CPU synchronization.
                # For excess <= 0, relu(excess) == 0 so log1p has finite grad everywhere.
                excess = loss_val - tau
                damped_val = tau + tau * torch.log1p(torch.relu(excess) / tau)
                loss_val = torch.where(excess > 0.0, damped_val, loss_val)
            scale = self.component_weights.get(comp, 1.0)
            if scale != 1.0:
                loss_val = loss_val * scale
            ctx.sup_losses[idx] = loss_val

    def collect_step_statistics(self, method, model, step: int, stats: dict[str, Any]) -> None:
        if self.grc_loss_soft_cap > 0.0:
            stats["grc_loss_soft_cap"] = self.grc_loss_soft_cap

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        non_unit = {k: v for k, v in sorted(self.component_weights.items()) if v != 1.0}
        if non_unit:
            sections["optimization"]["component_loss_weights"] = non_unit
        if self.grc_loss_soft_cap > 0.0:
            sections["optimization"]["grc_loss_soft_cap"] = self.grc_loss_soft_cap
