"""Eq. (4): Matched-pair counterfactual boundary calibration for abstention."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from training.data.abstention_v6 import LABEL

from .base import BatchContext, ShieldJevTrick, register_trick


def refusal_penalty(logits, row: dict[str, Any], active: bool):
    """False-abstention penalty -log(1 - p_absent) on answer-present rows."""
    import torch

    special = row["options"].index(LABEL)
    if not active or row["target"][special] == 1:
        return logits.sum() * 0
    ordinary = torch.cat((logits[:special], logits[special + 1 :])).float()
    return torch.logsumexp(logits.float(), 0) - torch.logsumexp(ordinary, 0)


def abstention_info(row: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and extract matched-pair abstention metadata from a record."""
    metadata = row.get("metadata", {})
    items = [metadata[key] for key in ("shield_jev_abstention", "abstention_v6") if key in metadata]
    if len(items) > 1:
        raise ValueError("Use only one abstention annotation per record")
    if not items:
        return None
    info = items[0]
    if not isinstance(info, dict) or info.get("role") not in ("present", "missing"):
        raise ValueError("Abstention role must be present or missing")
    if row["kind"] != "choice":
        raise ValueError("Answer-absent variants must be represented as Choice")
    if row["options"].count(LABEL) != 1:
        raise ValueError(f"Paired Choice requires one explicit {LABEL!r} option")
    target = row["target"]
    if any(value not in (0, 1) for value in target) or sum(target) != 1:
        raise ValueError("Paired abstention requires a unique hard target")
    index = row["options"].index(LABEL)
    if target[index] != int(info["role"] == "missing"):
        raise ValueError("Abstention role and target disagree")
    if not isinstance(info.get("parent_id"), str) or not info["parent_id"]:
        raise ValueError("Abstention annotations require the original parent_id")
    if not isinstance(info.get("pair_id"), str) or not info["pair_id"]:
        raise ValueError("Abstention annotations require pair_id")
    return info


@register_trick
class PairedRefusalContrastTrick(ShieldJevTrick):
    name = "paired_refusal_contrast"
    category = "abstention"
    order = 60
    description = "Eq. (4): In-microbatch (present, missing) counterfactual abstention with false-refusal penalty and margin hinges."
    defaults = {
        "enabled": True,
        "batch_assignment": "paired-length-balanced",
        "refusal_pair_loss_weight": 1.42,
        "refusal_pair_margin": 0.72,
        "refusal_present_sep_scale": 1.35,
        "abstention_penalty_weight": 0.25,
        "abstention_missing_weight": 0.0,
        "refusal_present_hinge_weight": 0.84,
        "refusal_missing_hinge_weight": 0.56,
        "refusal_present_max_prob": 0.08,
        "refusal_missing_min_prob": 0.72,
    }
    repo_reference = "training/methods/shield_jev/tricks/paired_refusal.py"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.abstention_penalty_weight = float(getattr(args, "abstention_penalty_weight", 1.0))
        self.abstention_missing_weight = float(getattr(args, "abstention_missing_weight", 0.0))
        self.refusal_present_hinge_weight = float(getattr(args, "refusal_present_hinge_weight", 0.0))
        self.refusal_missing_hinge_weight = float(getattr(args, "refusal_missing_hinge_weight", 0.0))
        self.refusal_present_max_prob = float(getattr(args, "refusal_present_max_prob", 0.12))
        self.refusal_missing_min_prob = float(getattr(args, "refusal_missing_min_prob", 0.75))
        self.refusal_pair_loss_weight = float(getattr(args, "refusal_pair_loss_weight", 0.0))
        self.refusal_pair_margin = float(getattr(args, "refusal_pair_margin", 0.65))
        self.refusal_present_sep_scale = float(getattr(args, "refusal_present_sep_scale", 1.0))

        for name, val in (
            ("abstention_penalty_weight", self.abstention_penalty_weight),
            ("abstention_missing_weight", self.abstention_missing_weight),
            ("refusal_present_hinge_weight", self.refusal_present_hinge_weight),
            ("refusal_missing_hinge_weight", self.refusal_missing_hinge_weight),
            ("refusal_pair_loss_weight", self.refusal_pair_loss_weight),
        ):
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not (0.0 <= self.refusal_pair_margin <= 1.0):
            raise ValueError("refusal_pair_margin must be in [0.0, 1.0]")
        if not (0.0 < self.refusal_present_max_prob < 1.0 and 0.0 < self.refusal_missing_min_prob < 1.0):
            raise ValueError("refusal hinge probability thresholds must be in (0, 1)")

        ref_m_src = getattr(args, "reference_model_override", None) or getattr(args, "init_checkpoint", None) or args.model
        self.reference_model = str(Path(ref_m_src).resolve())
        self.reference: dict[tuple[str, str], bool] = {}
        if getattr(args, "reference_predictions", None):
            self._load_reference_predictions(Path(args.reference_predictions))

    def _load_reference_predictions(self, path: Path) -> None:
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                item = json.loads(line)
                key = (item.get("source_id"), item.get("id"))
                if not all(isinstance(value, str) and value for value in key):
                    raise ValueError("Reference predictions require source_id and original id")
                if type(item.get("correct")) is not bool:
                    raise ValueError("Reference correct must be an explicit boolean")
                if str(Path(item["reference_model"]).resolve()) != self.reference_model:
                    raise ValueError("Reference predictions use a different initial model")
                if key in self.reference:
                    raise ValueError(f"Duplicate original reference: {key}")
                self.reference[key] = item["correct"]

    def needs_present_reference(self) -> bool:
        return bool(self.abstention_penalty_weight or self.refusal_present_hinge_weight)

    def initial_correct(self, row: dict[str, Any], info: dict[str, Any]) -> bool:
        key = (row.get("source_id"), info["parent_id"])
        explicit = info.get("initial_correct")
        cached = self.reference.get(key)
        if explicit is not None:
            if type(explicit) is not bool or not info.get("reference_model"):
                raise ValueError("initial_correct requires boolean and reference_model")
            if str(Path(info["reference_model"]).resolve()) != self.reference_model:
                raise ValueError("Inline g refers to a different initial model")
            if cached is not None and cached != explicit:
                raise ValueError("Inline and file reference labels disagree")
            return explicit
        if cached is None:
            raise ValueError(f"Missing initial-model correctness for original record {key}")
        return cached

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument(
            "--reference-predictions",
            help="JSONL of source_id,id,correct,reference_model for original training questions",
        )
        parser.add_argument("--abstention-penalty-weight", type=float, default=1.0)
        parser.add_argument("--abstention-missing-weight", type=float, default=0.0)
        parser.add_argument("--refusal-present-hinge-weight", type=float, default=0.0)
        parser.add_argument("--refusal-missing-hinge-weight", type=float, default=0.0)
        parser.add_argument("--refusal-present-max-prob", type=float, default=0.12)
        parser.add_argument("--refusal-missing-min-prob", type=float, default=0.75)
        parser.add_argument("--refusal-pair-loss-weight", type=float, default=0.0)
        parser.add_argument("--refusal-pair-margin", type=float, default=0.65)
        parser.add_argument("--refusal-present-sep-scale", type=float, default=1.0)

    @classmethod
    def validate_args(cls, args, error_fn) -> None:
        for name in (
            "abstention_penalty_weight",
            "abstention_missing_weight",
            "refusal_present_hinge_weight",
            "refusal_missing_hinge_weight",
            "refusal_present_max_prob",
            "refusal_missing_min_prob",
            "refusal_pair_loss_weight",
            "refusal_pair_margin",
            "refusal_present_sep_scale",
        ):
            if not math.isfinite(getattr(args, name)):
                error_fn(f"{name} must be finite")
        if any(
            getattr(args, n) < 0
            for n in (
                "abstention_penalty_weight",
                "abstention_missing_weight",
                "refusal_present_hinge_weight",
                "refusal_missing_hinge_weight",
                "refusal_pair_loss_weight",
            )
        ):
            error_fn("Refusal loss weights must be nonnegative")
        if not (0.0 <= args.refusal_pair_margin <= 1.0):
            error_fn("refusal_pair_margin must be in [0.0, 1.0]")
        if not (0.0 < args.refusal_present_max_prob < 1.0 and 0.0 < args.refusal_missing_min_prob < 1.0):
            error_fn("refusal hinge probability thresholds must be in (0, 1)")

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        if not config.get("enabled"):
            return {
                "refusal_pair_loss_weight": 0.0,
                "abstention_missing_weight": 0.0,
                "refusal_present_hinge_weight": 0.0,
                "refusal_missing_hinge_weight": 0.0,
                "abstention_penalty_weight": float(config.get("abstention_penalty_weight", 0.25)),
            }
        return {
            "batch_assignment": str(config.get("batch_assignment", "paired-length-balanced")),
            "refusal_pair_loss_weight": float(config.get("refusal_pair_loss_weight", 1.42)),
            "refusal_pair_margin": float(config.get("refusal_pair_margin", 0.72)),
            "refusal_present_sep_scale": float(config.get("refusal_present_sep_scale", 1.35)),
            "abstention_penalty_weight": float(config.get("abstention_penalty_weight", 0.25)),
            "abstention_missing_weight": float(config.get("abstention_missing_weight", 0.0)),
            "refusal_present_hinge_weight": float(config.get("refusal_present_hinge_weight", 0.84)),
            "refusal_missing_hinge_weight": float(config.get("refusal_missing_hinge_weight", 0.56)),
            "refusal_present_max_prob": float(config.get("refusal_present_max_prob", 0.08)),
            "refusal_missing_min_prob": float(config.get("refusal_missing_min_prob", 0.72)),
        }

    @classmethod
    def is_enabled(cls, args) -> bool:
        return bool(
            float(getattr(args, "abstention_penalty_weight", 1.0)) > 0.0
            or float(getattr(args, "abstention_missing_weight", 0.0)) > 0.0
            or float(getattr(args, "refusal_present_hinge_weight", 0.0)) > 0.0
            or float(getattr(args, "refusal_missing_hinge_weight", 0.0)) > 0.0
            or float(getattr(args, "refusal_pair_loss_weight", 0.0)) > 0.0
            or bool(getattr(args, "reference_predictions", None))
        )

    def prepare_data(self, method, rows, tokenizer, rank: int, world: int) -> None:
        if not self.needs_present_reference():
            return
        if getattr(rows, "is_indexed", False):
            counts = rows.manifest.get("supervision_counts")
            if counts is None:
                counts = rows.manifest.get("train", {}).get("supervision_counts")
            if not (counts and counts.get("present", 0)):
                return
            if not self.reference or not self.args.reference_predictions:
                raise ValueError("Indexed present rows with a nonzero penalty need fixed reference predictions")
            if rank == 0:
                import orjson

                observed = 0
                with (rows.root / rows.info["data"]["path"]).open("rb") as stream:
                    for line in stream:
                        row = orjson.loads(line)
                        info = abstention_info(row)
                        if info and info["role"] == "present":
                            key = (row["source_id"], info["parent_id"])
                            if key not in self.reference:
                                raise ValueError(f"Missing fixed reference prediction for {key}")
                            self.initial_correct(row, info)
                            observed += 1
                if observed != counts["present"]:
                    raise ValueError(
                        f"Indexed present count {counts['present']} disagrees with the {observed} actual rows"
                    )
                print(
                    json.dumps(
                        {
                            "event": "verified_indexed_present",
                            "rows": observed,
                            "reference_model": self.reference_model,
                        }
                    ),
                    flush=True,
                )
            return
        for row in rows:
            info = abstention_info(row)
            if info is not None and info["role"] == "present":
                self.initial_correct(row, info)

    def configure_model_metadata(self, method, model) -> None:
        model.abstention_config.update(
            penalty_weight=self.abstention_penalty_weight,
            missing_weight=self.abstention_missing_weight,
            present_hinge_weight=self.refusal_present_hinge_weight,
            missing_hinge_weight=self.refusal_missing_hinge_weight,
            reference_model=self.reference_model,
            reference_predictions=getattr(self.args, "reference_predictions", None),
            g="fixed_initial_model_correctness",
        )

    def _missing_penalty(self, logits, row: dict[str, Any]):
        import torch

        special = row["options"].index(LABEL)
        z_f = logits.float()
        p_ref = z_f.softmax(dim=-1)[special]
        extra = z_f.sum() * 0
        if self.abstention_missing_weight > 0.0:
            extra = extra + self.abstention_missing_weight * (torch.logsumexp(z_f, dim=0) - z_f[special])
        if self.refusal_missing_hinge_weight > 0.0:
            extra = extra + self.refusal_missing_hinge_weight * torch.relu(
                self.refusal_missing_min_prob - p_ref
            ).square()
        return extra

    def _present_penalty(self, logits, row: dict[str, Any], info: dict[str, Any]):
        if not self.needs_present_reference():
            return None
        import torch

        special = row["options"].index(LABEL)
        z_f = logits.float()
        p_ref = z_f.softmax(dim=-1)[special]
        g = int(self.initial_correct(row, info))
        extra = z_f.sum() * 0
        if self.abstention_penalty_weight > 0.0:
            extra = extra + self.abstention_penalty_weight * (1 + g) * refusal_penalty(logits, row, True)
        if self.refusal_present_hinge_weight > 0.0:
            extra = extra + self.refusal_present_hinge_weight * (0.5 + 0.5 * g) * torch.relu(
                p_ref - self.refusal_present_max_prob
            ).square()
        return extra

    def add_row_loss(self, logits, row: dict[str, Any]):
        info = abstention_info(row)
        if info is None:
            return None
        if info["role"] == "missing":
            return self._missing_penalty(logits, row)
        return self._present_penalty(logits, row, info)

    def after_row_losses(self, ctx: BatchContext) -> None:
        if self.refusal_pair_loss_weight <= 0.0 or len(ctx.rows) < 2:
            return
        import torch
        from torch.nn import functional as F

        by_pair: dict[str, dict[str, tuple[int, dict[str, Any]]]] = {}
        for index, row in enumerate(ctx.rows):
            info = abstention_info(row)
            if info is not None:
                by_pair.setdefault(info["pair_id"], {})[info["role"]] = (index, row)
        for pdict in by_pair.values():
            if "present" not in pdict or "missing" not in pdict:
                continue
            ip, rp = pdict["present"]
            im, rm = pdict["missing"]
            zp = ctx.logits[ip].float()
            zm = ctx.logits[im].float()
            sp_p = rp["options"].index(LABEL)
            sp_m = rm["options"].index(LABEL)
            p_ref_p = zp.softmax(dim=-1)[sp_p]
            p_ref_m = zm.softmax(dim=-1)[sp_m]
            prob_gap = torch.relu(self.refusal_pair_margin - (p_ref_m - p_ref_p)).square()
            gold_i = rp["target"].index(1)
            ord_m = torch.cat((zm[:sp_m], zm[sp_m + 1 :]))
            logit_sep = (zm[sp_m] - ord_m.max()) + self.refusal_present_sep_scale * (zp[gold_i] - zp[sp_p])
            pair_pen = self.refusal_pair_loss_weight * (prob_gap + 0.35 * F.softplus(1.5 - logit_sep))
            ctx.sup_losses[ip] = ctx.sup_losses[ip] + 0.5 * pair_pen
            ctx.sup_losses[im] = ctx.sup_losses[im] + 0.5 * pair_pen

    def contribute_identity(self, method, sections: dict[str, Any]) -> None:
        opt = sections["optimization"]
        if self.refusal_pair_loss_weight > 0.0:
            opt["refusal_pair_loss_weight"] = self.refusal_pair_loss_weight
            opt["refusal_pair_margin"] = self.refusal_pair_margin
        if self.abstention_missing_weight > 0.0:
            opt["abstention_missing_weight"] = self.abstention_missing_weight
        if self.refusal_present_hinge_weight > 0.0:
            opt["refusal_present_hinge_weight"] = self.refusal_present_hinge_weight
            opt["refusal_present_max_prob"] = self.refusal_present_max_prob
        if self.refusal_missing_hinge_weight > 0.0:
            opt["refusal_missing_hinge_weight"] = self.refusal_missing_hinge_weight
            opt["refusal_missing_min_prob"] = self.refusal_missing_min_prob
        if self.refusal_present_sep_scale != 1.0:
            opt["refusal_present_sep_scale"] = self.refusal_present_sep_scale
