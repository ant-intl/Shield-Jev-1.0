"""Selective frozen-reference KL replay trick for general anchor rows."""
from __future__ import annotations

import math
from typing import Any

from ..distillation import candidate_kl, is_general_replay
from .base import BatchContext, ShieldJevTrick, register_trick


@register_trick
class SelectiveKLTrick(ShieldJevTrick):
    name = "selective_kl_replay"
    category = "regularization"
    order = 35
    description = "Apply frozen reference-model KL ONLY to records with training_family=general and joint_component=general."
    defaults = {
        "enabled": True,
        "kl_weight": 2.5,
        "kl_temperature": 2.0,
        "kl_field": "metadata.routing.apply_ref_kl",
        "expected_general_per_step": 46,
    }
    repo_reference = "training/methods/shield_jev/tricks/selective_kl.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.general_kl_weight = float(getattr(args, "general_kl_weight", 0.0))
        if not math.isfinite(self.general_kl_weight) or self.general_kl_weight < 0:
            raise ValueError("general_kl_weight must be finite and nonnegative")
        self.general_kl_temperature = float(getattr(args, "general_kl_temperature", 1.0))
        if not math.isfinite(self.general_kl_temperature) or self.general_kl_temperature <= 0.0:
            raise ValueError("general_kl_temperature must be finite and positive")
        self.expected_general = getattr(args, "expected_general_per_step", 0)
        if type(self.expected_general) is not int or self.expected_general < 0:
            raise ValueError("expected_general_per_step must be a nonnegative integer")

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--general-kl-weight",
            type=float,
            default=0.0,
            help="Frozen base Elephant output KL on explicitly tagged general replay",
        )
        parser.add_argument(
            "--general-kl-temperature",
            type=float,
            default=1.0,
            help="Softmax temperature T for frozen-reference KL (with T^2 scaling; T>1 constrains non-top-1 tail)",
        )
        parser.add_argument(
            "--expected-general-per-step",
            type=int,
            default=0,
            help="Fail an update whose global count of KL general replay questions differs; zero disables",
        )
        parser.add_argument(
            "--reference-model-override",
            default=None,
            help="Override reference_model path when warm-starting via init_checkpoint",
        )

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        if not math.isfinite(args.general_kl_weight) or args.general_kl_weight < 0:
            error_fn("general_kl_weight must be finite and nonnegative")
        if not math.isfinite(args.general_kl_temperature) or args.general_kl_temperature <= 0.0:
            error_fn("general_kl_temperature must be finite and positive")
        if type(args.expected_general_per_step) is not int or args.expected_general_per_step < 0:
            error_fn("expected_general_per_step must be a nonnegative integer")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        if not config.get("enabled"):
            return {"general_kl_weight": 0.0, "general_kl_temperature": 1.0, "expected_general_per_step": 0}
        return {
            "general_kl_weight": float(config.get("kl_weight", 2.5)),
            "general_kl_temperature": float(config.get("kl_temperature", 1.0)),
            "expected_general_per_step": int(config.get("expected_general_per_step", 0)),
        }

    @classmethod
    def is_enabled(cls, args) -> bool:
        return bool(
            float(getattr(args, "general_kl_weight", 0.0)) > 0.0
            or int(getattr(args, "expected_general_per_step", 0)) > 0
        )

    @classmethod
    def on_disabled_model(cls, method, model) -> None:
        if method.args.resume_training:
            saved_weight = model.distillation_config.get("general_kl_weight", 0.0)
            if saved_weight != method.args.general_kl_weight:
                raise ValueError("Resume checkpoint KL weight differs from the training configuration")

    def prepare_data(self, method, rows, tokenizer, rank: int, world: int) -> None:
        if not self.general_kl_weight:
            return
        if getattr(rows, "is_indexed", False):
            families = rows.manifest.get("training_family_counts", {})
            if families.get("general", 0) < 1 or sum(families.values()) != len(rows):
                raise ValueError("KL requires explicit validated training-family counts")
            return
        for row in rows:
            is_general_replay(row, required=True)

    def attach_model(self, method, model) -> None:
        if method.args.resume_training:
            saved_weight = model.distillation_config.get("general_kl_weight", 0.0)
            if saved_weight != self.general_kl_weight:
                raise ValueError("Resume checkpoint KL weight differs from the training configuration")
            saved_temp = float(model.distillation_config.get("temperature", 1.0))
            if saved_temp != self.general_kl_temperature:
                raise ValueError("Resume checkpoint KL temperature differs from the training configuration")
        if self.general_kl_weight:
            model.validate_frozen_reference()

    def configure_model_metadata(self, method, model) -> None:
        model.distillation_config["temperature"] = self.general_kl_temperature

    def before_forward(self, ctx: BatchContext) -> None:
        general = ctx.ensure_general_indices(required=bool(self.general_kl_weight))
        if not self.general_kl_weight:
            return
        if (
            getattr(ctx.model, "mc_logit_bias", None) is not None
            and any(ctx.rows[index]["kind"] == "multi-choice" for index in general)
        ):
            raise ValueError("A learned multi-choice readout cannot be distilled toward its own output")
        if general:
            values = ctx.model.frozen_reference_logits([ctx.rows[index] for index in general])
            if len(values) != len(general):
                raise ValueError("Reference output count differs from its input batch")
            ctx.teacher = dict(zip(general, values))

    def after_row_losses(self, ctx: BatchContext) -> None:
        import torch

        ctx.kl_weight_default = self.general_kl_weight
        ctx.kl_losses = torch.stack(
            [
                candidate_kl(value, ctx.teacher[index], row["kind"], temperature=self.general_kl_temperature)
                if index in ctx.teacher
                else value.sum() * 0
                for index, (value, row) in enumerate(zip(ctx.logits, ctx.rows))
            ]
        )

    def collect_step_statistics(self, method, model, step: int, stats: dict[str, Any]) -> None:
        general = stats.get("general_questions", 0)
        if self.expected_general and int(round(general)) != self.expected_general:
            raise ValueError(
                f"Update {step + 1} has {general} general replay questions; expected {self.expected_general}"
            )

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        if self.general_kl_temperature != 1.0:
            sections["optimization"]["general_kl_temperature"] = self.general_kl_temperature
