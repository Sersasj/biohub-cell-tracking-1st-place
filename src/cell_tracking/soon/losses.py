from __future__ import annotations
import torch
import torch.nn.functional as F

TVERSKY_GAMMA = 4.0 / 3.0
TVERSKY_ALPHA_EVENT = 0.5
TVERSKY_BETA_EVENT = 0.5
TVERSKY_ALPHA_INTERPHASE = 0.3
TVERSKY_BETA_INTERPHASE = 0.7


def balanced_bce_with_logits(logit, target, keep=None):
    """Per-map class-balanced BCE (CZII-style 0.5 / n_class)."""
    pos = target > 0.5
    neg = ~pos
    if keep is not None:
        pos = pos & keep
        neg = neg & keep
    n_pos = pos.sum().clamp_min(1.0)
    n_neg = neg.sum().clamp_min(1.0)
    w = torch.where(pos, 0.5 / n_pos, torch.where(neg, 0.5 / n_neg, torch.zeros_like(n_neg)))
    return (w * F.binary_cross_entropy_with_logits(logit, target, reduction="none")).sum()


def focal_tversky(prob, target, alpha, beta, gamma=TVERSKY_GAMMA, eps=1.0, keep=None):
    """(1 - Tversky)^γ over spatial dims. ``prob`` is sigmoid(logits)."""
    dims = tuple(range(1, prob.ndim))
    if keep is not None:
        w = keep.to(prob.dtype)
        prob = prob * w
        target = target * w
    else:
        w = 1.0
    tp = (prob * target).sum(dim=dims)
    fp = (prob * (w - target)).sum(dim=dims)
    fn = ((w - prob) * target).sum(dim=dims)
    ti = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return ((1.0 - ti) ** float(gamma)).mean()


def aux_dense_loss(logits, targets, frame_mask, y, noisy_src=None, ignore=None, zero_topk=0, tversky=True):
    """Mean over valid (sample, frame) of Balanced-BCE + Focal-Tversky."""
    valid = frame_mask > 0.5
    if not valid.any():
        return logits.sum() * 0.0
    parts = []
    for b in range(logits.shape[0]):
        recall_heavy = int(y[b]) == 0 or (noisy_src is not None and bool(noisy_src[b] > 0.5))
        alpha = TVERSKY_ALPHA_INTERPHASE if recall_heavy else TVERSKY_ALPHA_EVENT
        beta = TVERSKY_BETA_INTERPHASE if recall_heavy else TVERSKY_BETA_EVENT
        for c in range(logits.shape[1]):
            if not bool(valid[b, c]):
                continue
            logit = logits[b, c : c + 1]
            tgt = targets[b, c : c + 1]
            prob = torch.sigmoid(logit)
            keep = None if ignore is None else ~ignore[b, c : c + 1]
            if not bool((tgt > 0).any()):
                base_bce = balanced_bce_with_logits(logit, tgt, keep)
                if zero_topk > 0:
                    flat = logit[keep] if keep is not None else logit.flatten()
                    k = min(int(zero_topk), flat.numel())
                    if k > 0:
                        topk_logits, _ = torch.topk(flat, k)
                        zero_loss = F.binary_cross_entropy_with_logits(topk_logits, torch.zeros_like(topk_logits))
                        parts.append(base_bce + zero_loss)
                    else:
                        parts.append(base_bce)
                else:
                    parts.append(base_bce)
                continue
            bce = balanced_bce_with_logits(logit, tgt, keep)
            parts.append(bce + focal_tversky(prob, tgt, alpha, beta, keep=keep) if tversky else bce)
    return torch.stack(parts).mean()
