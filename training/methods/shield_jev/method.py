"""Calibrated Multi-Task Decision Adaptation (CMDA) training method."""
from __future__ import annotations

import json
import math
from pathlib import Path

from training.data.abstention_v6 import LABEL

from .model import ShieldJevModel
from .prompt import encode_row
from .tricks import BatchContext, TRICK_REGISTRY
from .tricks.paired_refusal import abstention_info


def cosine_rate(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return float(step) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total - warmup))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def constant_rate(step: int) -> float:
    return 1.0


class ShieldJevMethod:
    NAME = "shield_jev_report"

    def __init__(self, args):
        self.args = args
        args.general_kl_weight = getattr(args, "general_kl_weight", 0.0)
        self.active_tricks, self.inactive_tricks = TRICK_REGISTRY.instantiate(args)
        self.tricks_by_name = {trick.name: trick for trick in self.active_tricks}

        ref_m_src = getattr(args, "reference_model_override", None) or getattr(args, "init_checkpoint", None) or args.model
        self.reference_model = str(Path(ref_m_src).resolve())

        self.data_identity = None
        self.world_size = None
        self.latest_statistics = None
        self._loss_statistics = None
        self._micro_counts = None
        self._model = None

    @property
    def reference(self):
        ref_trick = self.tricks_by_name.get("paired_refusal_contrast")
        return ref_trick.reference if ref_trick is not None else {}

    @staticmethod
    def file_identity(path):
        path = Path(path).resolve()
        stat = path.stat()
        return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def prepare_data(self, rows, tokenizer, rank: int, world: int):
        self.world_size = world
        if getattr(rows, "is_indexed", False):
            self.data_identity = rows.identity()
            lengths = rows.lengths
            if len(lengths) != len(rows) or (len(lengths) and int(max(lengths)) > self.args.max_length):
                raise ValueError("Prepared training lengths exceed the configured max_length")
            counts = rows.manifest.get("supervision_counts")
            if counts is None:
                counts = rows.manifest.get("train", {}).get("supervision_counts")
            if not isinstance(counts, dict) or sum(counts.values()) != len(rows):
                raise ValueError("Prepared data must include validated supervision counts")
        else:
            self.data_identity = [self.file_identity(path) for path in self.args.train_data]
            counts = {"ordinary": 0, "multi-choice": 0, "present": 0, "missing": 0}
            for row in rows:
                info = abstention_info(row)
                if info is None:
                    counts["multi-choice" if row["kind"] == "multi-choice" else "ordinary"] += 1
                else:
                    counts[info["role"]] += 1

        for trick in self.active_tricks:
            trick.prepare_data(self, rows, tokenizer, rank, world)

        if rank == 0:
            print(
                json.dumps(
                    {
                        "event": "shield_jev_supervision",
                        **counts,
                        "active_tricks": [trick.name for trick in self.active_tricks],
                        "reference_model": self.reference_model,
                        "reference_rows": len(self.reference),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    def encode_input(self, tokenizer, row: dict):
        return encode_row(tokenizer, row, use_cache=False)

    def build_model(self, device):
        checkpoint = self.args.resume_training or self.args.init_checkpoint
        if checkpoint:
            model = ShieldJevModel.load(
                checkpoint,
                device=device,
                model_id=self.args.model,
                trainable=True,
            )
            if model.lora_rank != self.args.lora_rank or model.max_length != self.args.max_length:
                raise ValueError("Initial checkpoint LoRA rank/context differs from configuration")
        else:
            model = ShieldJevModel(
                self.args.model,
                self.args.revision,
                device,
                self.args.lora_rank,
                self.args.max_length,
            )
        threshold = getattr(self.args, "activation_checkpoint_tokens", 0)
        if type(threshold) is not int or threshold < 0:
            raise ValueError("activation_checkpoint_tokens must be a nonnegative integer")
        model.activation_checkpoint_tokens = threshold

        for trick_cls in self.inactive_tricks:
            trick_cls.on_disabled_model(self, model)
        for trick in self.active_tricks:
            trick.attach_model(self, model)

        self._model = model
        model.abstention_config = {
            "option": LABEL,
            "penalty_weight": float(getattr(self.args, "abstention_penalty_weight", 0.25)),
            "missing_weight": float(getattr(self.args, "abstention_missing_weight", 0.0)),
            "present_hinge_weight": float(getattr(self.args, "refusal_present_hinge_weight", 0.0)),
            "missing_hinge_weight": float(getattr(self.args, "refusal_missing_hinge_weight", 0.0)),
            "reference_model": self.reference_model,
            "reference_predictions": getattr(self.args, "reference_predictions", None),
            "g": "fixed_initial_model_correctness",
            "brier_weight": self.args.brier_weight,
        }
        model.distillation_config = {
            "general_kl_weight": float(getattr(self.args, "general_kl_weight", 0.0)),
            "general_supervised_weight": float(getattr(self.args, "general_supervised_weight", 1.0)),
            "temperature": float(getattr(self.args, "general_kl_temperature", 1.0)),
            "reference": "frozen_base_with_disabled_lora",
            "reference_model": str(Path(self.args.model).resolve()),
            "scope": "training_family=general and joint_component=general (default general)",
            "categorical_reduction": "sum_candidates",
            "multi_choice_reduction": "mean_independent_bernoulli",
            "batch_reduction": "mean_all_questions",
        }
        for trick in self.active_tricks:
            trick.configure_model_metadata(self, model)
        return model

    def loss(self, logits, row: dict):
        eval_row = row
        for trick in self.active_tricks:
            eval_row = trick.transform_row_for_loss(logits, eval_row)
        base = None
        for trick in self.active_tricks:
            base = trick.compute_row_loss(logits, eval_row)
            if base is not None:
                break
        if base is None:
            raise ValueError(f"No active trick computed a base loss for kind={eval_row.get('kind')!r}")
        base_scale = 1.0
        for trick in self.active_tricks:
            scale = trick.scale_base_loss(logits, row)
            if scale is not None:
                base_scale *= float(scale)
        total = base if base_scale == 1.0 else (base * base_scale)
        for trick in self.active_tricks:
            extra = trick.add_row_loss(logits, row)
            if extra is not None:
                total = total + extra
        return total

    def loss_module(self, model):
        import torch
        from torch import nn

        method = self

        class Loss(nn.Module):
            def __init__(self):
                super().__init__()
                self.scorer = model

            def forward(self, rows):
                ctx = BatchContext(method=method, model=self.scorer, rows=rows)
                for trick in method.active_tricks:
                    trick.before_forward(ctx)

                ctx.logits = self.scorer(rows)
                if len(ctx.logits) != len(rows) or any(self.scorer.last_skipped):
                    raise ValueError("Shield-Jev 1.0 must score every complete input")

                sup_list = []
                for value, eval_row, w_sup in zip(ctx.logits, ctx.eval_rows, ctx.row_sup_weights):
                    if w_sup == 0.0:
                        sup_list.append(value.sum() * 0)
                    elif w_sup == 1.0:
                        sup_list.append(method.loss(value, eval_row))
                    else:
                        sup_list.append(w_sup * method.loss(value, eval_row))
                ctx.sup_losses = sup_list

                for trick in method.active_tricks:
                    trick.after_row_losses(ctx)

                supervised = torch.stack(ctx.sup_losses)
                kl = (
                    ctx.kl_losses
                    if ctx.kl_losses is not None
                    else torch.stack([value.sum() * 0 for value in ctx.logits])
                )
                general_count = len(ctx.ensure_general_indices(required=False))

                if method._loss_statistics is not None:
                    actual_count = next(method._micro_counts)
                    factor = actual_count / len(rows)
                    values = torch.stack(
                        (
                            supervised.detach().sum() * factor,
                            kl.detach().sum() * factor,
                            supervised.new_tensor(actual_count),
                            supervised.new_tensor(general_count * factor),
                        )
                    )
                    method._loss_statistics.add_(values.double())

                if any(w is not None for w in ctx.row_kl_weights):
                    kl_weights = torch.tensor(
                        [ctx.kl_weight_default if w is None else w for w in ctx.row_kl_weights],
                        device=kl.device,
                        dtype=kl.dtype,
                    )
                    return (supervised + kl_weights * kl).mean()
                return (supervised + ctx.kl_weight_default * kl).mean()

        return Loss()

    def metrics(self, logits, rows, selected):
        from metrics.calibration import decision_probabilities, evaluate_decisions

        return evaluate_decisions(
            rows,
            [decision_probabilities(z.detach().float().cpu().tolist(), r["kind"]) for z, r in zip(logits, rows)],
            selected,
        )

    def update(self, ddp, optimizer, scheduler, rows, step, rank, world, args, execution, cycle):
        import torch
        import torch.distributed as dist
        from training.runtime.ddp_batches import rank_micro_plan

        device = next(ddp.parameters()).device
        self._loss_statistics = torch.zeros(4, dtype=torch.float64, device=device)
        assignment = getattr(args, "batch_assignment", "original")
        plan_kwargs = {}
        if assignment == "paired-length-balanced":
            if getattr(args, "planned_max_batch_size", None) is not None:
                plan_kwargs["max_pack_rows"] = int(args.planned_max_batch_size)
            if getattr(args, "batch_token_budget", None) is not None:
                plan_kwargs["pack_token_budget"] = int(args.batch_token_budget)
            if getattr(args, "max_padding_ratio", None) is not None:
                plan_kwargs["max_padding_ratio"] = float(args.max_padding_ratio)
        plan = rank_micro_plan(
            rows,
            step,
            rank,
            world,
            args.train_batch_size,
            args.accumulation,
            cycle,
            assignment,
            **plan_kwargs,
        )
        self._micro_counts = iter(len(batch) for batch in plan)
        try:
            optimizer.zero_grad(set_to_none=True)
            loss, count = execution.backward(ddp, rows, step, rank, world, args, cycle)
            norm = torch.nn.utils.clip_grad_norm_([p for p in ddp.parameters() if p.requires_grad], 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient")
            optimizer.step()
            scheduler.step()

            statistics = self._loss_statistics
            if dist.is_initialized():
                dist.all_reduce(statistics)
            supervised, kl, total_count, general = statistics.cpu().tolist()
            self.latest_statistics = {
                "supervised_loss": supervised / max(total_count, 1),
                "general_kl_loss": kl / max(total_count, 1),
                "weighted_kl_loss": args.general_kl_weight * kl / max(total_count, 1),
                "kl_per_general_question": kl / max(general, 1),
                "general_questions": int(general),
                "questions": int(total_count),
                "general_kl_weight": args.general_kl_weight,
            }
            for trick in self.active_tricks:
                trick.collect_step_statistics(self, self._model, step, self.latest_statistics)
            return loss, count, norm
        finally:
            self._loss_statistics = None
            self._micro_counts = None

    def training_identity(self):
        if self.data_identity is None or self.world_size is None:
            raise RuntimeError("Training data must be prepared before checkpointing")
        args = self.args
        assignment = getattr(args, "batch_assignment", "original")
        assignment_policy = {} if assignment == "original" else {"batch_assignment": assignment + "-v1"}
        sections = {
            "optimization": {
                name: getattr(args, name)
                for name in (
                    "steps",
                    "lr",
                    "warmup_fraction",
                    "lora_rank",
                    "max_length",
                    "brier_weight",
                    "abstention_penalty_weight",
                    "general_kl_weight",
                )
            },
            "policy": {
                "global_batch": self.world_size * args.train_batch_size * args.accumulation,
                "world_size": self.world_size,
                "train_batch_size": args.train_batch_size,
                "accumulation": args.accumulation,
                "seed": args.seed,
                "shuffle": args.shuffle,
                **assignment_policy,
            },
            "extra_top": {},
        }
        for trick in self.active_tricks:
            trick.contribute_identity(self, sections)

        return {
            "method": self.NAME,
            "data": self.data_identity,
            "model": str(Path(args.model).resolve()),
            "revision": args.revision,
            "initial_checkpoint": str(Path(args.init_checkpoint).resolve()) if args.init_checkpoint else None,
            "reference_predictions": (
                self.file_identity(args.reference_predictions) if args.reference_predictions else None
            ),
            "policy": sections["policy"],
            "optimization": sections["optimization"],
            **sections["extra_top"],
        }

    def build_optimizer(self, model, args):
        import torch

        lora_wd = 0.0
        extra_groups = []
        for trick in self.active_tricks:
            wd = trick.backbone_weight_decay()
            if wd is not None:
                lora_wd = wd
            extra_groups.extend(trick.param_groups(model, args))

        trainable = [p for p in model.parameters() if p.requires_grad]
        use_fused = (
            bool(trainable)
            and all(p.is_cuda for p in trainable)
            and not torch.are_deterministic_algorithms_enabled()
            and torch.cuda.get_device_name(trainable[0].device) not in ("PPU-ZW810", "PPU-ZW810E")
        )
        adamw_kwargs = {"lr": args.lr, "betas": (0.9, 0.95), "eps": 1e-8}
        if use_fused:
            adamw_kwargs["fused"] = True

        if not extra_groups:
            return torch.optim.AdamW(trainable, weight_decay=lora_wd, **adamw_kwargs)

        excluded = {id(param) for group in extra_groups for param in group["params"]}
        backbone = [p for p in trainable if id(p) not in excluded]
        groups = [{"params": backbone, "lr": args.lr, "weight_decay": lora_wd, "schedule": "cosine"}]
        groups.extend(extra_groups)
        return torch.optim.AdamW(groups, weight_decay=0.0, **adamw_kwargs)

    @staticmethod
    def build_scheduler(optimizer, args):
        from functools import partial
        from torch.optim.lr_scheduler import LambdaLR

        warmup = round(args.steps * args.warmup_fraction)
        cos_fn = partial(cosine_rate, warmup=warmup, total=args.steps)
        schedule_map = {"constant": constant_rate, "cosine": cos_fn}
        lambdas = [schedule_map[g.get("schedule", "cosine")] for g in optimizer.param_groups]
        return LambdaLR(optimizer, lambdas)
