"""Strictly proper log, spherical and ordinal scoring objective."""

import torch

from .rps import ranked_probability_score


# Proper scoring loss（越小越好，负奖励）：
# reward = Σ y_k log p_k + w_sph·(y·p/||p||_2) - w_rps·RPS(p,y)；
# loss = -mean(reward)。严格恰当评分鼓励模型报告真实概率。
def proper_scoring_loss(logits, target, spherical_weight=0.5, rps_weight=0.0):
    target = target.to(device=logits.device, dtype=logits.dtype)
    probabilities = torch.softmax(logits, dim=-1)
    log_score = (target * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
    spherical = (target * probabilities).sum(dim=-1) / probabilities.norm(dim=-1).clamp_min(1e-9)
    reward = log_score + spherical_weight * spherical
    if rps_weight:
        per_row_rps = (
            probabilities.cumsum(-1)[..., :-1] - target.cumsum(-1)[..., :-1]
        ).square().mean(dim=-1)
        reward = reward - rps_weight * per_row_rps
    return -reward.mean()
