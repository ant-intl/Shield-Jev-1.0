"""Permutation-consistency objective."""

import torch


# 对称排列 KL 损失（越小越好）：
# L_perm = 1/2·[KL(p||q)+KL(q||p)]，q 必须先映射回原选项顺序。
def symmetric_permutation_kl(logits, permuted_logits, inverse_permutation):
    restored = permuted_logits.index_select(-1, inverse_permutation.to(permuted_logits.device))
    log_p = torch.log_softmax(logits, dim=-1)
    log_q = torch.log_softmax(restored, dim=-1)
    p, q = log_p.exp(), log_q.exp()
    kl_pq = (p * (log_p - log_q)).sum(dim=-1)
    kl_qp = (q * (log_q - log_p)).sum(dim=-1)
    return (0.5 * (kl_pq + kl_qp)).mean()
