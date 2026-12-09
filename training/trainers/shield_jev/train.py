"""Train Shield-Jev / Shield-Jev 1.0 (CMDA) from a JSON recipe or CLI flags."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from training.methods.shield_jev.tricks import TRICK_REGISTRY
from training.runtime.training_loop import parser as common_parser, run


def parser():
    p = common_parser()
    for action in p._actions:
        if action.dest == "method":
            action.choices = ("shield_jev",)
            action.default = "shield_jev"
        if action.dest == "revision":
            action.required = False
            action.default = "main"
    p.add_argument(
        "--config",
        type=Path,
        help="JSON recipe (flat fields and/or declarative 'tricks' block); CLI values override it",
    )
    p.add_argument("--print-config", action="store_true")
    p.add_argument("--list-tricks", action="store_true", help="Print registered CMDA tricks and exit")
    p.add_argument(
        "--model-source",
        help="Shared NAS base model directory staged once per node into --model before loading",
    )
    p.add_argument(
        "--init-checkpoint",
        help="Compatible inference checkpoint; begins a new optimizer schedule",
    )
    p.add_argument(
        "--activation-checkpoint-tokens",
        type=int,
        default=0,
        help="Keep activations for padded batches at or below this token count; 0 recomputes all",
    )
    p.add_argument(
        "--batch-assignment",
        choices=("original", "length-balanced", "paired-length-balanced"),
        default="paired-length-balanced",
        help="Distribute each unchanged global batch across ranks",
    )
    p.add_argument("--length-window-updates", type=int, default=1)
    p.add_argument("--planned-max-batch-size", type=int, default=2)
    p.add_argument("--max-padding-ratio", type=float, default=1.25)
    p.add_argument("--attention-cost-scale", type=float, default=1024.0)
    p.add_argument("--local-data-cache", help="Instance-local cache for indexed prepared data")
    p.add_argument(
        "--stop-after-step",
        type=int,
        help="Stop after this global update without changing the total learning-rate schedule",
    )
    p.add_argument(
        "--first-checkpoint-step",
        type=int,
        default=0,
        help="Save an additional resumable checkpoint at this global step; zero disables it",
    )
    p.add_argument(
        "--inference-checkpoint-every",
        type=int,
        default=0,
        help="Save inference weights every N global steps; full checkpoints take precedence",
    )

    for trick_cls in TRICK_REGISTRY.all():
        trick_cls.add_arguments(p)

    p.set_defaults(
        brier_weight=None,
        lora_rank=None,
        lr=None,
        steps=None,
        max_length=None,
        seed=42,
        calibration_rows=0,
        shuffle=False,
        method="shield_jev",
    )
    return p


def _expand_recipe(raw_recipe: dict, error_fn) -> dict:
    recipe = dict(raw_recipe)
    tricks_cfg = recipe.pop("tricks", None)
    expanded: dict = {}
    if tricks_cfg is not None:
        try:
            expanded = TRICK_REGISTRY.expand_pipeline_tricks(tricks_cfg)
        except ValueError as exc:
            error_fn(str(exc))
    expanded.update(recipe)
    return expanded


def configuration(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    pre.add_argument("--list-tricks", action="store_true")
    selected, _ = pre.parse_known_args(argv)
    if selected.list_tricks:
        return argparse.Namespace(list_tricks=True)

    p = parser()
    if selected.config:
        raw_recipe = json.loads(selected.config.read_text())
        if not isinstance(raw_recipe, dict):
            p.error("Configuration must be a JSON object")
        recipe = _expand_recipe(raw_recipe, p.error)
        actions = {action.dest: action for action in p._actions}
        unknown = set(recipe) - set(actions)
        if unknown:
            p.error("Unknown configuration fields: " + ", ".join(sorted(unknown)))
        p.set_defaults(**recipe)
        for key in recipe:
            if actions[key].required:
                actions[key].required = False

    args = p.parse_args(argv)
    for name in ("lr", "steps", "max_length"):
        if getattr(args, name) is None:
            p.error(f"{name} must be explicitly configured")
    if not 1 <= args.max_length <= 16384:
        p.error("max_length must be between 1 and 16384")
    for name in ("first_checkpoint_step", "inference_checkpoint_every"):
        value = getattr(args, name)
        if type(value) is not int or value < 0:
            p.error(f"{name} must be a nonnegative integer")
    if type(args.activation_checkpoint_tokens) is not int or args.activation_checkpoint_tokens < 0:
        p.error("activation_checkpoint_tokens must be a nonnegative integer")
    if args.batch_assignment not in ("original", "length-balanced", "paired-length-balanced"):
        p.error("batch_assignment must be original, length-balanced, or paired-length-balanced")
    for name in ("length_window_updates", "planned_max_batch_size", "batch_token_budget"):
        value = getattr(args, name)
        if type(value) is not int or value < 1:
            p.error(f"{name} must be a positive integer")
    if not math.isfinite(args.max_padding_ratio) or args.max_padding_ratio < 1:
        p.error("max_padding_ratio must be finite and at least 1")
    if not math.isfinite(args.attention_cost_scale) or args.attention_cost_scale <= 0:
        p.error("attention_cost_scale must be finite and positive")
    if args.steps != -1 and args.steps < 1:
        p.error("steps must be positive, or -1 for one data pass")
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error("lr must be finite and positive")
    if not args.train_data:
        p.error("train_data is required")
    if args.execution != "ddp" or args.candidate_token_budget:
        p.error("Use complete candidate sets and the shared DDP runtime")

    for trick_cls in TRICK_REGISTRY.all():
        trick_cls.validate_args(args, p.error)

    args.start_step = 0
    if args.resume_training:
        checkpoint = Path(args.resume_training).resolve()
        receipt = json.loads((checkpoint / "checkpoint.json").read_text())
        if not receipt.get("optimizer_state") or not (checkpoint / "training_state.pt").is_file():
            p.error("resume_training requires a complete optimizer-state checkpoint")
        args.resume_training = str(checkpoint)
        args.start_step = int(receipt["step"])
    if args.stop_after_step is not None and args.stop_after_step <= args.start_step:
        p.error("stop_after_step must exceed the completed checkpoint step")
    if args.checkpoint_archive:
        p.error("Checkpoint archive is not supported by the shared runtime")
    if not args.output and not args.outputs:
        p.error("Set output or outputs to an explicit run directory outside source")
    args.config = str(args.config.resolve()) if args.config else None
    return args


def main(argv=None):
    args = configuration(argv)
    if getattr(args, "list_tricks", False):
        print(json.dumps(TRICK_REGISTRY.describe(), ensure_ascii=False, indent=2))
        return
    if args.print_config:
        print(json.dumps(vars(args), ensure_ascii=False, indent=2, default=str))
        return
    print(
        json.dumps(
            {
                "event": "trainer_starting",
                "rank": int(os.environ.get("RANK", 0)),
                "config": args.config,
                "resume": bool(args.resume_training),
            }
        ),
        flush=True,
    )
    from training.methods.shield_jev import ShieldJevMethod

    run(args, ShieldJevMethod(args))


if __name__ == "__main__":
    main()
