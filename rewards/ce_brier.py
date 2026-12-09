"""Cross-entropy with Brier regularization."""

import torch

from .ce import cross_entropy_loss


# CE+Brier 损失（越小越好）：
# L = CE(p,y) + λ_B · Σ_k (p_k-y_k)^2。
def ce_brier_loss(logits, target, brier_weight=0.1):
    target = target.to(device=logits.device, dtype=logits.dtype)
    probabilities = torch.softmax(logits, dim=-1)
    brier = ((probabilities - target) ** 2).sum(dim=-1).mean()
    return cross_entropy_loss(logits, target) + brier_weight * brier


def validate_target(logits, target):
    if (target.shape != logits.shape or target.numel() == 0
            or not torch.isfinite(target).all() or not ((target == 0) | (target == 1)).all()):
        raise ValueError('multi-choice target must be an aligned binary multi-hot vector')


def multilabel_loss(logits, target, brier_weight=0.0):
    logits = logits.float()
    target = target.to(device=logits.device, dtype=logits.dtype)
    validate_target(logits, target)
    return (torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            + brier_weight * (logits.sigmoid() - target).square().mean())
