"""Frozen-reference forward KL for general replay and gold-general anchoring."""
from __future__ import annotations

import math


def is_general_replay(row: dict, required: bool = False) -> bool:
    family = (row.get("metadata") or {}).get("training_family")
    if required and family not in ("grc", "general"):
        raise ValueError("KL training requires metadata.training_family=grc/general on every row")
    return family == "general" and (row.get("metadata") or {}).get("joint_component", "general") == "general"


def candidate_kl(student_logits, reference_logits, kind: str, *, temperature: float = 1.0):
    """Forward KL(reference || student) at temperature T with Hinton T^2 scaling."""
    import torch
    from torch.nn import functional as F

    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"KL temperature must be finite and positive, got {temperature!r}")
    student = student_logits.float()
    reference = reference_logits.detach().to(device=student.device, dtype=torch.float32)
    if student.ndim != 1 or student.shape != reference.shape or student.numel() < 1:
        raise ValueError("Reference/student candidate vectors must have equal nonempty shapes")
    if not bool(torch.isfinite(student).all()) or not bool(torch.isfinite(reference).all()):
        raise FloatingPointError("Nonfinite student/reference candidate scores")

    scale = 1.0
    if temp != 1.0:
        student = student / temp
        reference = reference / temp
        scale = temp * temp

    if kind == "multi-choice":
        positive = reference.sigmoid()
        negative = (-reference).sigmoid()
        return scale * (
            positive * (F.logsigmoid(reference) - F.logsigmoid(student))
            + negative * (F.logsigmoid(-reference) - F.logsigmoid(-student))
        ).mean()
    if kind not in ("choice", "noul", "score"):
        raise ValueError(f"Unsupported decision type for KL: {kind!r}")
    log_reference = F.log_softmax(reference, dim=-1)
    return scale * (log_reference.exp() * (log_reference - F.log_softmax(student, dim=-1))).sum()
