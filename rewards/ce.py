"""Cross-entropy objective."""

import torch


# 交叉熵损失（越小越好）：
# CE(p,y) = -Σ_k y_k log p_k，其中 p = softmax(logits)。
def cross_entropy_loss(logits, target):
    target = target.to(device=logits.device, dtype=logits.dtype)
    return -(target * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
