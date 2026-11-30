"""Stable generalized CE; q is a detached controller output."""

import torch
from torch import nn
from torch.nn import functional as F


class LossLearningLoss(nn.Module):
    def forward(self, logits, targets, q=0.0, reduction="mean"):
        logp = F.log_softmax(logits, dim=1).gather(1, targets[:, None]).squeeze(1)
        q = torch.as_tensor(q, dtype=logp.dtype, device=logp.device).detach()
        if not torch.isfinite(q).all() or (q < 0).any() or (q > 1).any():
            raise ValueError("q must be finite in [0,1]")
        safe = torch.where(q == 0, torch.ones_like(q), q)
        loss = torch.where(q == 0, -logp, -torch.expm1(q * logp) / safe)
        if reduction == "none":
            return loss
        if reduction != "mean":
            raise ValueError("reduction must be none or mean")
        return loss.mean()


def focal_loss(logits, targets, gamma=2.0):
    logp = F.log_softmax(logits, dim=1).gather(1, targets[:, None]).squeeze(1)
    return (-(1 - logp.exp()).pow(gamma) * logp).mean()


def elr_loss(logits, targets, ids, ema_targets, lam=3.0, beta=0.7):
    """Early-learning regularization (Liu et al., NeurIPS 2020).

    ``ema_targets`` is an (N, K) buffer of temporally ensembled predictions indexed by
    stable training IDs. It is updated in place without gradient; the regularizer
    log(1 - <t_i, p_i>) pulls predictions toward their own early-learning targets.
    """
    p = F.softmax(logits, dim=1).clamp(1e-4, 1 - 1e-4)
    with torch.no_grad():
        ema_targets[ids] = beta * ema_targets[ids] + (1 - beta) * (p / p.sum(1, keepdim=True))
    regularizer = torch.log1p(-(ema_targets[ids] * p).sum(1).clamp(max=1 - 1e-6)).mean()
    return F.cross_entropy(logits, targets) + lam * regularizer
