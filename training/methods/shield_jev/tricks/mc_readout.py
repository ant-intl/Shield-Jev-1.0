"""Eqs. (2)-(3): Five-scalar monotonic multi-select readout and asymmetric BCE+Brier+margin loss.

Implements CMDA threshold decoupling:
    q_i = sigmoid((z_i - b_mc - s(z, K)) / exp(eta_mc))
    s(z, K) = u_1 * (mean(z) - stopgrad(b_mc))
            + u_2 * (logsumexp(z) - log(K) - stopgrad(b_mc))
            + u_3 * (log(max(K, 2)) - log(4))
with five trainable scalars (b_mc, eta_mc, u_1, u_2, u_3). Preserves a frozen
zero `mc_context_proj` tensor when saving/loading so checkpoints from arm23 (9B)
and arm26 (27B) are 100% binary-compatible.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .base import ShieldJevTrick, register_trick


class MCReadoutStrategy:
    """Identity multi-choice readout (disabled)."""

    context_adaptive: bool = False
    stats_only: bool = False

    def transform(self, model, scores: list[Any], rows: list[dict[str, Any]]) -> list[Any]:
        return scores

    def state(self, model) -> dict[str, Any] | None:
        return None


class ScalarMCReadout(MCReadoutStrategy):
    """Two-scalar global bias and log-temperature on multi-choice logits."""

    context_adaptive: bool = False
    stats_only: bool = False

    def transform(self, model, scores: list[Any], rows: list[dict[str, Any]]) -> list[Any]:
        import torch

        bias = model.mc_logit_bias
        log_temperature = model.mc_log_temperature
        scale = torch.exp(-log_temperature)
        anchor = (bias + log_temperature) * 0
        return [
            (value - bias) * scale if row["kind"] == "multi-choice" else value + anchor
            for value, row in zip(scores, rows)
        ]

    def state(self, model) -> dict[str, Any] | None:
        bias = getattr(model, "mc_logit_bias", None)
        if bias is None:
            return None
        log_temperature = float(model.mc_log_temperature.detach())
        return {
            "form": "sigmoid((candidate_logit - bias) / exp(log_temperature))",
            "applies_to": "multi-choice",
            "bias": float(bias.detach()),
            "log_temperature": log_temperature,
            "temperature": math.exp(log_temperature),
        }


class StatsOnlyMCReadout(ScalarMCReadout):
    """Eq. (2): Five-scalar monotonic multi-select readout (b_mc, eta_mc, u_1, u_2, u_3)."""

    context_adaptive: bool = True
    stats_only: bool = True

    def _stats_vector(self, z_f, bias):
        import torch

        k = max(len(z_f), 1)
        z_mean = z_f.mean() - bias.detach()
        z_lse = torch.logsumexp(z_f, dim=0) - math.log(k) - bias.detach()
        log_k = z_f.new_tensor(math.log(max(k, 2)) - math.log(4.0))
        return torch.stack((z_mean, z_lse, log_k))

    def transform(self, model, scores: list[Any], rows: list[dict[str, Any]]) -> list[Any]:
        import torch

        bias = model.mc_logit_bias
        scale = torch.exp(-model.mc_log_temperature)
        anchor = (bias + model.mc_log_temperature + model.mc_stats_weight.sum()) * 0
        out = []
        for value, row in zip(scores, rows):
            if row["kind"] != "multi-choice":
                out.append(value + anchor)
                continue
            z_f = value.float()
            stats_vec = self._stats_vector(z_f, bias)
            dyn_bias = bias + (model.mc_stats_weight * stats_vec).sum()
            out.append((z_f - dyn_bias) * scale + anchor)
        return out

    def state(self, model) -> dict[str, Any] | None:
        base = super().state(model)
        if base is None:
            return None
        base.update(
            form="sigmoid((candidate_logit - stats_bias(z, K)) / exp(log_temperature))",
            context_adaptive=True,
            stats_weight=[float(x) for x in model.mc_stats_weight.detach().cpu().tolist()],
            context_proj_norm=float(model.mc_context_proj.weight.detach().float().norm().item())
            if getattr(model, "mc_context_proj", None) is not None
            else 0.0,
            stats_only=True,
        )
        return base


def install_mc_readout(
    model,
    bias: float,
    log_temperature: float = 0.0,
    *,
    trainable: bool = True,
    stats_only: bool = True,
) -> MCReadoutStrategy:
    import torch
    from torch import nn

    if not (math.isfinite(bias) and math.isfinite(log_temperature)):
        raise ValueError("Multi-choice readout values must be finite")
    device = model.slot_weight.device
    model.mc_logit_bias = nn.Parameter(torch.tensor(float(bias), device=device), requires_grad=trainable)
    model.mc_log_temperature = nn.Parameter(
        torch.tensor(float(log_temperature), device=device), requires_grad=trainable
    )
    if stats_only:
        hidden_size = int(model.slot_weight.shape[1])
        proj = nn.Linear(hidden_size, 1, bias=False, device=device, dtype=torch.float32)
        nn.init.zeros_(proj.weight)
        proj.requires_grad_(False)
        model.mc_context_proj = proj
        model.mc_stats_weight = nn.Parameter(
            torch.zeros(3, device=device, dtype=torch.float32), requires_grad=trainable
        )
        strategy: MCReadoutStrategy = StatsOnlyMCReadout()
    else:
        model.mc_context_proj = None
        model.register_parameter("mc_stats_weight", None)
        strategy = ScalarMCReadout()
    model._mc_readout = strategy
    return strategy


@register_trick
class MCReadoutTrick(ShieldJevTrick):
    name = "mc_stats_readout"
    category = "readout"
    order = 30
    description = "Eqs. (2)-(3): Five-scalar monotonic multi-select readout + negative-weighted BCE, Brier, and set-margin loss."
    defaults = {
        "enabled": True,
        "mc_learnable_calibration": True,
        "mc_context_readout": True,
        "mc_stats_only": True,
        "mc_bias_init": 7.6626,
        "mc_log_temperature_init": 0.0,
        "mc_calibration_lr": 5e-4,
        "mc_neg_weight": 1.38,
        "mc_brier_mean": True,
        "mc_brier_weight": 2.2,
        "mc_margin_weight": 0.38,
        "mc_margin": 0.38,
        "mc_neg_margin_scale": 1.44,
    }
    repo_reference = "training/methods/shield_jev/tricks/mc_readout.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.mc_calibration = bool(getattr(args, "mc_learnable_calibration", False))
        self.mc_stats_only = bool(getattr(args, "mc_stats_only", False))
        self.mc_neg_weight = float(getattr(args, "mc_neg_weight", 1.0))
        self.mc_brier_mean = bool(getattr(args, "mc_brier_mean", False))
        raw_bw = getattr(args, "mc_brier_weight", None)
        self.mc_brier_weight = None if raw_bw is None else float(raw_bw)
        self.mc_margin_weight = float(getattr(args, "mc_margin_weight", 0.0))
        self.mc_margin = float(getattr(args, "mc_margin", 0.38))
        self.mc_neg_margin_scale = float(getattr(args, "mc_neg_margin_scale", 1.0))

        if self.mc_stats_only and not self.mc_calibration:
            raise ValueError("mc_stats_only requires mc_learnable_calibration")
        if not math.isfinite(self.mc_neg_weight) or self.mc_neg_weight <= 0:
            raise ValueError("mc_neg_weight must be finite and positive")
        if not math.isfinite(self.mc_neg_margin_scale) or self.mc_neg_margin_scale <= 0:
            raise ValueError("mc_neg_margin_scale must be finite and positive")
        if self.mc_brier_weight is not None and (not math.isfinite(self.mc_brier_weight) or self.mc_brier_weight < 0):
            raise ValueError("mc_brier_weight must be finite and nonnegative")
        if not math.isfinite(self.mc_margin_weight) or self.mc_margin_weight < 0:
            raise ValueError("mc_margin_weight must be finite and nonnegative")
        if not math.isfinite(self.mc_margin) or self.mc_margin < 0:
            raise ValueError("mc_margin must be finite and nonnegative")
        if self.mc_calibration:
            for name in ("mc_bias_init", "mc_log_temperature_init", "mc_calibration_lr"):
                if not math.isfinite(getattr(args, name)):
                    raise ValueError(f"{name} must be finite")
            if args.mc_calibration_lr <= 0:
                raise ValueError("mc_calibration_lr must be positive")
        self.custom_multi_choice_loss = (
            self.mc_brier_mean
            or self.mc_neg_weight != 1.0
            or self.mc_brier_weight is not None
            or self.mc_margin_weight > 0.0
        )

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--mc-learnable-calibration",
            action="store_true",
            help="Learn bias and log-temperature on multi-choice candidate logits",
        )
        parser.add_argument(
            "--mc-context-readout",
            action="store_true",
            help="Compatibility flag for recipes using mc_stats_only=True",
        )
        parser.add_argument(
            "--mc-stats-only",
            action="store_true",
            help="Enable Eq. (2) five-scalar monotonic readout (b_mc, eta_mc, u_1, u_2, u_3)",
        )
        parser.add_argument("--mc-bias-init", type=float, default=0.0)
        parser.add_argument("--mc-log-temperature-init", type=float, default=0.0)
        parser.add_argument(
            "--mc-calibration-lr",
            type=float,
            default=5e-4,
            help="Constant AdamW rate for the five readout scalars",
        )
        parser.add_argument("--mc-neg-weight", type=float, default=1.0, help="BCE weight w_- on negative candidates")
        parser.add_argument(
            "--mc-brier-mean",
            action="store_true",
            help="Average the multi-choice Brier term over K candidates (Eq. 3)",
        )
        parser.add_argument(
            "--mc-brier-weight",
            type=float,
            default=None,
            help="Multi-choice Brier coefficient lambda_mc; unset uses brier_weight",
        )
        parser.add_argument("--mc-margin-weight", type=float, default=0.0, help="Set-separation margin weight")
        parser.add_argument("--mc-margin", type=float, default=0.38, help="Target logit margin from zero")
        parser.add_argument(
            "--mc-neg-margin-scale",
            type=float,
            default=1.0,
            help="Multiplier on the negative-option term inside set-margin loss",
        )

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        for name in (
            "mc_bias_init",
            "mc_log_temperature_init",
            "mc_calibration_lr",
            "mc_neg_weight",
            "mc_margin_weight",
            "mc_margin",
            "mc_neg_margin_scale",
        ):
            if not math.isfinite(getattr(args, name)):
                error_fn(f"{name} must be finite")
        if args.mc_calibration_lr <= 0 or args.mc_neg_weight <= 0 or args.mc_neg_margin_scale <= 0:
            error_fn("mc_calibration_lr, mc_neg_weight, and mc_neg_margin_scale must be positive")
        if args.mc_stats_only and not args.mc_learnable_calibration:
            error_fn("mc_stats_only requires mc_learnable_calibration")
        if args.mc_brier_weight is not None and (not math.isfinite(args.mc_brier_weight) or args.mc_brier_weight < 0):
            error_fn("mc_brier_weight must be finite and nonnegative")
        if args.mc_margin_weight < 0 or args.mc_margin < 0:
            error_fn("mc_margin_weight and mc_margin must be nonnegative")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        if not config.get("enabled"):
            return {
                "mc_learnable_calibration": False,
                "mc_context_readout": False,
                "mc_stats_only": False,
            }
        stats_only = bool(config.get("mc_stats_only", True))
        out: dict[str, Any] = {
            "mc_learnable_calibration": bool(config.get("mc_learnable_calibration", True)),
            "mc_context_readout": stats_only,
            "mc_stats_only": stats_only,
            "mc_bias_init": float(config.get("mc_bias_init", 7.6626)),
            "mc_log_temperature_init": float(config.get("mc_log_temperature_init", 0.0)),
            "mc_calibration_lr": float(config.get("mc_calibration_lr", 5e-4)),
            "mc_neg_weight": float(config.get("mc_neg_weight", 1.38)),
            "mc_brier_mean": bool(config.get("mc_brier_mean", True)),
            "mc_margin_weight": float(config.get("mc_margin_weight", 0.38)),
            "mc_margin": float(config.get("mc_margin", 0.38)),
            "mc_neg_margin_scale": float(config.get("mc_neg_margin_scale", 1.44)),
        }
        if config.get("mc_brier_weight") is not None:
            out["mc_brier_weight"] = float(config["mc_brier_weight"])
        return out

    @classmethod
    def is_enabled(cls, args) -> bool:
        return bool(
            getattr(args, "mc_learnable_calibration", False)
            or getattr(args, "mc_brier_mean", False)
            or getattr(args, "mc_neg_weight", 1.0) != 1.0
            or getattr(args, "mc_brier_weight", None) is not None
            or getattr(args, "mc_margin_weight", 0.0) > 0.0
        )

    @classmethod
    def allowed_reference_param_names(cls) -> set[str]:
        return {"mc_logit_bias", "mc_log_temperature", "mc_stats_weight", "mc_context_proj.weight"}

    @classmethod
    def save_model(cls, model, out_dir: Path, config: dict[str, Any]) -> None:
        import torch

        readout = model.multi_choice_readout_state()
        if readout is None:
            return
        config["multi_choice_readout"] = readout
        if readout.get("stats_only") or readout.get("context_adaptive"):
            payload_ctx = {
                "context_proj_weight": model.mc_context_proj.weight.detach().cpu(),
                "stats_weight": model.mc_stats_weight.detach().cpu(),
            }
            torch.save(payload_ctx, out_dir / "mc_context_readout.pt")

    @classmethod
    def load_model(cls, model, out_dir: Path, config: dict[str, Any], device, trainable: bool) -> None:
        import torch

        readout = config.get("multi_choice_readout")
        if readout is None:
            return
        stats_only = bool(readout.get("stats_only", False))
        if readout.get("spectrum_readout", False):
            raise ValueError("SpectrumMCReadout is not part of the clean Shield-Jev CMDA release")
        if readout.get("context_adaptive", False) and not stats_only:
            raise ValueError("Non-stats ContextMCReadout is not part of the clean Shield-Jev CMDA release")
        model.enable_multi_choice_readout(
            readout["bias"],
            readout["log_temperature"],
            trainable=trainable,
            stats_only=stats_only,
        )
        if not stats_only:
            return
        ctx_path = out_dir / "mc_context_readout.pt"
        if not ctx_path.is_file():
            raise ValueError("Missing mc_context_readout.pt for stats_only multi-choice checkpoint")
        ctx_state = torch.load(ctx_path, map_location=device, weights_only=True)
        pw = ctx_state["context_proj_weight"]
        sw = ctx_state["stats_weight"]
        if (
            pw.shape != model.mc_context_proj.weight.shape
            or sw.shape != model.mc_stats_weight.shape
            or not bool(torch.isfinite(pw).all())
            or not bool(torch.isfinite(sw).all())
        ):
            raise ValueError("Invalid saved multi-choice readout tensors")
        with torch.no_grad():
            model.mc_context_proj.weight.copy_(pw)
            model.mc_stats_weight.copy_(sw)

    @classmethod
    def on_disabled_model(cls, method, model) -> None:
        if model.multi_choice_readout_state() is not None:
            model.set_multi_choice_readout_trainable(False)

    def attach_model(self, method, model) -> None:
        if not self.mc_calibration:
            if model.multi_choice_readout_state() is not None:
                model.set_multi_choice_readout_trainable(False)
            return
        saved_state = model.multi_choice_readout_state()
        if saved_state is None:
            model.enable_multi_choice_readout(
                self.args.mc_bias_init,
                self.args.mc_log_temperature_init,
                trainable=True,
                stats_only=self.mc_stats_only,
            )
            return
        if bool(saved_state.get("stats_only", False)) != self.mc_stats_only:
            raise ValueError("Checkpoint multi-choice stats_only mode differs from recipe")
        model.set_multi_choice_readout_trainable(True)

    def compute_row_loss(self, logits, row: dict[str, Any]):
        if row["kind"] != "multi-choice" or not self.custom_multi_choice_loss:
            return None
        import torch
        from torch.nn import functional as F

        z = logits.float()
        y = z.new_tensor(row["target"])
        if z.shape != y.shape or not ((y == 0) | (y == 1)).all():
            raise ValueError("Expected multi-hot target")
        weight = torch.where(y > 0, torch.ones_like(y), torch.full_like(y, self.mc_neg_weight))
        squared = (z.sigmoid() - y).square()
        brier = squared.mean() if self.mc_brier_mean else squared.sum()
        scale = self.args.brier_weight if self.mc_brier_weight is None else self.mc_brier_weight
        total = F.binary_cross_entropy_with_logits(z, y, weight=weight) + scale * brier
        if self.mc_margin_weight > 0.0:
            pos = y > 0.5
            neg = ~pos
            margin_term = z.sum() * 0
            if bool(neg.any()):
                margin_term = margin_term + self.mc_neg_margin_scale * F.softplus(z[neg].max() + self.mc_margin)
            if bool(pos.any()):
                margin_term = margin_term + F.softplus(self.mc_margin - z[pos].min())
            total = total + self.mc_margin_weight * margin_term
        return total

    def param_groups(self, model, args) -> list[dict[str, Any]]:
        if not self.mc_calibration:
            return []
        scalars = model.multi_choice_scalar_parameters()
        if not scalars:
            return []
        return [
            {
                "params": scalars,
                "lr": args.mc_calibration_lr,
                "weight_decay": 0.0,
                "schedule": "constant",
            }
        ]

    def collect_step_statistics(self, method, model, step: int, stats: dict[str, Any]) -> None:
        readout = model.multi_choice_readout_state() if model is not None else None
        if readout is None:
            return
        stats.update(
            mc_logit_bias=readout["bias"],
            mc_log_temperature=readout["log_temperature"],
        )
        if readout.get("stats_only"):
            stats["mc_stats_weight"] = readout["stats_weight"]

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        if self.mc_calibration:
            mc_readout_id: dict[str, Any] = {
                name: getattr(self.args, name)
                for name in ("mc_bias_init", "mc_log_temperature_init", "mc_calibration_lr")
            }
            if self.mc_stats_only:
                mc_readout_id.update(context_adaptive=True, stats_only=True)
            sections["extra_top"]["multi_choice_readout"] = mc_readout_id
        if self.custom_multi_choice_loss:
            mc_loss_id: dict[str, Any] = {
                "negative_weight": self.mc_neg_weight,
                "brier_mean": self.mc_brier_mean,
                "brier_weight": self.mc_brier_weight,
            }
            if self.mc_margin_weight > 0.0:
                mc_loss_id.update(
                    margin_weight=self.mc_margin_weight,
                    margin=self.mc_margin,
                    neg_margin_scale=self.mc_neg_margin_scale,
                )
            sections["extra_top"]["multi_choice_loss"] = mc_loss_id
