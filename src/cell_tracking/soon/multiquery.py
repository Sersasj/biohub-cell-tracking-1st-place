from __future__ import annotations
import torch

GLOBAL_EPS = -1.0


def multi_query_collate(batch):
    """Flatten per-item lists of K samples into one batch (K varies per item)."""
    from torch.utils.data import default_collate

    return default_collate([s for group in batch for s in group])


def smoothed_ce(logit, y, eps, global_eps):
    """Per-sample CE with per-sample label smoothing; ``eps < 0`` takes ``global_eps``."""
    logp = torch.log_softmax(logit.float(), dim=-1)
    nll = -logp.gather(1, y.long().reshape(-1, 1))[:, 0]
    e = torch.where(eps < 0, torch.full_like(eps, float(global_eps)), eps)
    return (1.0 - e) * nll - e * logp.mean(dim=-1)
