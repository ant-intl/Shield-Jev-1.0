"""Ranked probability score for ordered outcomes."""

import torch


# RPS（有序类别的等级概率分，越小越好）：
# RPS(p,y) = [1/(K-1)] Σ_{k=1}^{K-1} (CDF_p(k)-CDF_y(k))^2。
def ranked_probability_score(probabilities, target):
    if probabilities.shape[-1] < 2:
        raise ValueError("RPS requires at least two ordered outcomes")
    target = target.to(device=probabilities.device, dtype=probabilities.dtype)
    difference = probabilities.cumsum(-1)[..., :-1] - target.cumsum(-1)[..., :-1]
    return difference.square().mean(dim=-1).mean()
