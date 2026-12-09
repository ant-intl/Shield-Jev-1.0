"""Focal objective for hard or soft targets."""

import torch


# Focal 损失（越小越好）：
# FL = -Σ_k y_k (1-p_k)^γ log p_k；γ=0 时退化为交叉熵。
def focal_loss(logits, target, gamma=2.0):
    target = target.to(device=logits.device, dtype=logits.dtype)
    log_probability = torch.log_softmax(logits, dim=-1)
    probability = log_probability.exp()
    return -(target * (1.0 - probability).pow(gamma) * log_probability).sum(dim=-1).mean()
