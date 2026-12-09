"""Verification tests for the clean Shield-Jev CMDA and jev_pipeline codebase."""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TRICKS = {
    "ce_brier",
    "component_loss_control",
    "general_hard_specialist",
    "lora_plus",
    "lora_regularization",
    "mc_stats_readout",
    "paired_refusal_contrast",
    "selective_kl_replay",
}

FORBIDDEN_IMPORTS = (
    "training.methods.v1",
    "training.methods.v2",
    "training.methods.v3",
    "training.methods.v4",
    "training.methods.v5",
    "training.methods.v6",
    "training.methods.v7",
    "training.methods.openjev",
    "training.methods.multi_choice",
    "training.methods.builtin_abstention",
    "training.methods.shield_jev.vision",
    "training.methods.shield_jev.tricks.builtin_abstention",
    "training.methods.shield_jev.tricks.vision",
    "training.runtime.checkpoint_soup",
    "jev_pipeline.orchestrator",
)


def test_no_forbidden_legacy_imports():
    offenders: list[tuple[str, str]] = []
    for py_file in ROOT.rglob("*.py"):
        if "tests" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                if any(name == bad or name.startswith(bad + ".") for bad in FORBIDDEN_IMPORTS):
                    offenders.append((str(py_file.relative_to(ROOT)), name))
    assert not offenders, f"Found forbidden legacy imports: {offenders}"


def test_trick_registry_contains_only_paper_cmda_tricks():
    from training.methods.shield_jev.tricks import TRICK_REGISTRY

    names = {cls.name for cls in TRICK_REGISTRY.all()}
    assert names == EXPECTED_TRICKS


@pytest.mark.parametrize("cfg_name", ["shield_jev_9b_arm23.json", "shield_jev_27b_arm26.json"])
def test_arm23_and_arm26_recipes_parse_and_validate(cfg_name: str):
    from training.trainers.shield_jev.train import configuration

    cfg_path = ROOT / "configs" / cfg_name
    args = configuration(["--config", str(cfg_path), "--print-config"])
    assert args.lora_rank == 32
    assert args.steps == 4000
    assert args.max_length == 16384
    assert args.mc_stats_only is True
    assert args.mc_learnable_calibration is True
    assert args.batch_assignment == "paired-length-balanced"
    assert args.general_kl_temperature == 2.0
    assert args.expected_general_per_step == 50
    if "9b" in cfg_name:
        assert args.brier_weight == 1.0
        assert args.grc_loss_soft_cap == 5.0
        assert args.general_hard_brier_weight == 0.25
        assert args.general_hard_label_smoothing == 0.018
        assert args.lora_plus_lr_ratio == 1.0
    else:
        assert args.brier_weight == 0.75
        assert args.grc_loss_soft_cap == 0.0
        assert args.general_hard_brier_weight == 0.12
        assert args.general_hard_label_smoothing == 0.0
        assert args.lora_plus_lr_ratio == 1.25


@pytest.mark.parametrize("cfg_name", ["pipeline_512k_9b.json", "pipeline_512k_27b.json"])
def test_jev_pipeline_configs_validate_and_translate(cfg_name: str):
    from jev_pipeline.runner import execute_pipeline

    cfg_path = ROOT / "configs" / cfg_name
    res = execute_pipeline(cfg_path, action="validate")
    assert res["action"] == "validate"
    desc = execute_pipeline(cfg_path, action="describe")
    assert desc["action"] == "describe"


def test_eq1_categorical_ce_brier_and_soft_cap():
    torch = pytest.importorskip("torch")
    from training.methods.shield_jev.tricks.base import BatchContext
    from training.methods.shield_jev.tricks.ce_brier import CEBrierTrick
    from training.methods.shield_jev.tricks.component_loss_control import ComponentLossControlTrick

    args = argparse.Namespace(brier_weight=1.0, categorical_label_smoothing=0.0, grc_loss_soft_cap=5.0, component_loss_weights=None)
    ce_trick = CEBrierTrick(args)
    cap_trick = ComponentLossControlTrick(args)

    logits = torch.tensor([2.0, 0.5, -1.0], requires_grad=True)
    row = {"kind": "choice", "options": ["A", "B", "C"], "target": [1, 0, 0], "metadata": {"joint_component": "grc"}}
    loss = ce_trick.compute_row_loss(logits, row)
    expected = -(torch.log_softmax(logits, -1)[0]) + ((torch.softmax(logits, -1) - torch.tensor([1.0, 0.0, 0.0])) ** 2).sum()
    assert torch.allclose(loss, expected, atol=1e-6)

    # Verify D_gold per-row brier override
    row_gold = {**row, "_brier_weight_override": 0.25}
    loss_gold = ce_trick.compute_row_loss(logits, row_gold)
    expected_gold = -(torch.log_softmax(logits, -1)[0]) + 0.25 * ((torch.softmax(logits, -1) - torch.tensor([1.0, 0.0, 0.0])) ** 2).sum()
    assert torch.allclose(loss_gold, expected_gold, atol=1e-6)

    # Verify C1-smooth soft cap above tau=5.0
    ctx = BatchContext(method=None, model=None, rows=[row])
    ctx.sup_losses = [torch.tensor(10.0)]
    cap_trick.after_row_losses(ctx)
    expected_capped = 5.0 + 5.0 * math.log1p((10.0 - 5.0) / 5.0)
    assert math.isclose(float(ctx.sup_losses[0].item()), expected_capped, rel_tol=1e-6)


def test_eq2_and_eq3_five_scalar_mc_readout_and_loss():
    torch = pytest.importorskip("torch")
    from training.methods.shield_jev.tricks.mc_readout import MCReadoutTrick, StatsOnlyMCReadout, install_mc_readout

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("slot_weight", torch.zeros(16, 8))
            self._mc_readout = None

    model = DummyModel()
    strategy = install_mc_readout(model, bias=7.6626, log_temperature=0.0, trainable=True, stats_only=True)
    assert isinstance(strategy, StatsOnlyMCReadout)
    assert model.mc_context_proj.weight.requires_grad is False

    # Verify monotonicity & exact 5 trainable scalars
    trainable_scalars = sum(p.numel() for p in (model.mc_logit_bias, model.mc_log_temperature, model.mc_stats_weight) if p.requires_grad)
    assert trainable_scalars == 5

    raw_z = torch.tensor([5.0, 7.0, 9.0, 11.0])
    row = {"kind": "multi-choice", "options": ["A", "B", "C", "D"], "target": [0, 0, 1, 1]}
    transformed = strategy.transform(model, [raw_z], [row])[0]
    assert torch.all(transformed[1:] > transformed[:-1])

    args = argparse.Namespace(
        brier_weight=1.0,
        mc_learnable_calibration=True,
        mc_stats_only=True,
        mc_bias_init=7.6626,
        mc_log_temperature_init=0.0,
        mc_calibration_lr=5e-4,
        mc_neg_weight=1.38,
        mc_brier_mean=True,
        mc_brier_weight=2.2,
        mc_margin_weight=0.38,
        mc_margin=0.38,
        mc_neg_margin_scale=1.44,
    )
    trick = MCReadoutTrick(args)
    loss = trick.compute_row_loss(transformed, row)
    assert torch.isfinite(loss) and loss.item() > 0.0


def test_eq4_paired_abstention_and_forward_kl():
    torch = pytest.importorskip("torch")
    from training.methods.shield_jev.distillation import candidate_kl
    from training.methods.shield_jev.tricks.base import BatchContext
    from training.methods.shield_jev.tricks.paired_refusal import PairedRefusalContrastTrick

    args = argparse.Namespace(
        model="/tmp/fake-model",
        abstention_penalty_weight=0.25,
        abstention_missing_weight=0.0,
        refusal_present_hinge_weight=0.84,
        refusal_missing_hinge_weight=0.56,
        refusal_present_max_prob=0.08,
        refusal_missing_min_prob=0.72,
        refusal_pair_loss_weight=1.42,
        refusal_pair_margin=0.72,
        refusal_present_sep_scale=1.35,
    )
    trick = PairedRefusalContrastTrick(args)
    ref_model = str(Path("/tmp/fake-model").resolve())
    row_pres = {
        "source_id": "s1",
        "id": "p1",
        "kind": "choice",
        "options": ["Opt1", "Opt2", "不在选项中"],
        "target": [1, 0, 0],
        "metadata": {
            "shield_jev_abstention": {
                "role": "present",
                "parent_id": "orig1",
                "pair_id": "pair1",
                "initial_correct": True,
                "reference_model": ref_model,
            }
        },
    }
    row_miss = {
        "source_id": "s1",
        "id": "m1",
        "kind": "choice",
        "options": ["Distractor", "Opt2", "不在选项中"],
        "target": [0, 0, 1],
        "metadata": {
            "shield_jev_abstention": {
                "role": "missing",
                "parent_id": "orig1",
                "pair_id": "pair1",
            }
        },
    }
    zp = torch.tensor([1.0, 0.2, 0.5], requires_grad=True)
    zm = torch.tensor([0.3, 0.1, 0.9], requires_grad=True)
    extra_p = trick.add_row_loss(zp, row_pres)
    extra_m = trick.add_row_loss(zm, row_miss)
    assert extra_p.item() > 0.0 and extra_m.item() > 0.0

    ctx = BatchContext(method=None, model=None, rows=[row_pres, row_miss])
    ctx.logits = [zp, zm]
    ctx.sup_losses = [extra_p, extra_m]
    before = [x.item() for x in ctx.sup_losses]
    trick.after_row_losses(ctx)
    assert ctx.sup_losses[0].item() > before[0]
    assert ctx.sup_losses[1].item() > before[1]

    # Forward KL at T=2.0 with T^2 scaling
    kl_same = candidate_kl(zp, zp.detach(), "choice", temperature=2.0)
    assert abs(kl_same.item()) < 1e-6
    kl_diff = candidate_kl(zp, zm.detach(), "choice", temperature=2.0)
    assert kl_diff.item() > 0.0
