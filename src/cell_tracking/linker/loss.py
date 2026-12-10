from __future__ import annotations
import torch
from cell_tracking.linker.support import masked_log_softmax


def _masked_scatter_logsumexp(
    values: torch.Tensor, index: torch.Tensor, n_bins: int, mask: torch.Tensor
) -> torch.Tensor:
    """Per-row log-sum-exp of ``values`` into ``n_bins``, skipping ``~mask``."""
    batch = values.shape[0]
    valid = mask.bool() & (index >= 0)
    safe = index.clamp(min=0)
    filled = values.masked_fill(~valid, float("-inf"))
    mx = values.new_full((batch, n_bins), float("-inf"))
    mx = mx.scatter_reduce(1, safe, filled, reduce="amax", include_self=True)
    gathered = mx.gather(1, safe)
    exp = (filled - gathered).exp()
    exp = torch.where(valid & torch.isfinite(exp), exp, torch.zeros_like(exp))
    acc = values.new_zeros((batch, n_bins))
    acc = acc.scatter_add(1, safe, exp)
    safe_acc = torch.where(acc > 0, acc, torch.ones_like(acc))
    return mx + safe_acc.log()


def compute_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    support_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Loss on one ``(n_src, n_t1)`` logit/target pair."""
    base = _dual_nll(logits, target, support_mask=support_mask, logit_match_t=None, logit_match_t1=None)
    return base


def _dual_nll(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    support_mask: torch.Tensor | None = None,
    logit_match_t: torch.Tensor | None = None,
    logit_match_t1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Negative log-likelihood of the dual-softmax assignment at annotated pairs."""
    from cell_tracking.linker.assign import dual_softmax_log_assignment

    log_p = dual_softmax_log_assignment(logits, logit_match_t, logit_match_t1, support_mask=support_mask)
    return -_masked_mean(log_p, target > 0)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``x[mask].mean()``, 0 (with a graph) when nothing is selected, without the host"""
    mask = mask.bool()
    return torch.where(mask, x, torch.zeros_like(x)).sum() / mask.sum().clamp_min(1)


def _config_targets(
    config_mask, config_kind, config_child1, config_child2, parent_kind, parent_child1, parent_child2, parent_mask
):
    """``(target_match, covered, supervised)`` for one shortlist batch."""
    target_kind = parent_kind.unsqueeze(-1)
    target_c1 = parent_child1.unsqueeze(-1)
    target_c2 = parent_child2.unsqueeze(-1)
    same_kind = config_kind == target_kind
    singleton = target_kind == 1
    fork = target_kind == 2
    target_match = (
        same_kind
        & (
            (target_kind == 0)
            | singleton & (config_child1 == target_c1)
            | fork
            & (
                (config_child1 == target_c1) & (config_child2 == target_c2)
                | (config_child1 == target_c2) & (config_child2 == target_c1)
            )
        )
        & config_mask
    )
    pm = parent_mask.bool()
    covered = target_match.any(dim=-1)
    return (target_match, covered, pm & covered)


def categorical_config_loss(
    config_logits: torch.Tensor,
    config_mask: torch.Tensor,
    config_kind: torch.Tensor,
    config_child1: torch.Tensor,
    config_child2: torch.Tensor,
    parent_kind: torch.Tensor,
    parent_child1: torch.Tensor,
    parent_child2: torch.Tensor,
    parent_mask: torch.Tensor,
    *,
    kind_weight: float | torch.Tensor | None = None,
    kind_focal_gamma: float = 0.0,
    kind_label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Masked categorical loss over empty, singleton, and fork configurations."""
    if config_logits.ndim != 3:
        raise ValueError(f"config_logits must be 3-D, got {config_logits.shape}")
    target_match, covered, supervised = _config_targets(
        config_mask, config_kind, config_child1, config_child2, parent_kind, parent_child1, parent_child2, parent_mask
    )
    log_p = masked_log_softmax(config_logits, config_mask, dim=-1)
    safe_log_p = torch.where(
        covered.unsqueeze(-1), log_p.masked_fill(~target_match, float("-inf")), torch.zeros_like(log_p)
    )
    target_log_p = torch.logsumexp(safe_log_p, dim=-1)
    if kind_weight is None and kind_focal_gamma <= 0.0 and (kind_label_smoothing <= 0.0):
        return -_masked_mean(target_log_p, supervised)
    p_c = torch.exp(log_p) * config_mask
    p_fork = torch.where(config_kind == 2, p_c, torch.zeros_like(p_c)).sum(dim=-1).clamp_min(1e-12)
    p_not_fork = torch.where(config_kind != 2, p_c, torch.zeros_like(p_c)).sum(dim=-1).clamp_min(1e-12)
    log_p_kind = torch.where(parent_kind == 2, p_fork.log(), p_not_fork.log())
    who_log_p = target_log_p - log_p_kind
    if kind_weight is None:
        kw = torch.ones_like(log_p_kind)
    else:
        kw = torch.as_tensor(kind_weight, dtype=log_p.dtype, device=log_p.device)
        if kw.ndim == 0:
            kw = kw.expand_as(log_p_kind)
        elif kw.shape != log_p_kind.shape and kw.ndim == 1 and (kw.shape[0] == log_p_kind.shape[0]):
            kw = kw.unsqueeze(-1).expand_as(log_p_kind)
    if kind_focal_gamma > 0.0:
        p_t = torch.where(parent_kind == 2, p_fork, p_not_fork).detach()
        kw = kw * (1.0 - p_t).clamp_min(0.0).pow(kind_focal_gamma)
    if kind_label_smoothing > 0.0:
        eps = float(kind_label_smoothing)
        log_p_kind = torch.where(parent_kind == 2, (1.0 - eps) * p_fork.log() + eps * p_not_fork.log(), log_p_kind)
    loss_per_parent = -(kw * log_p_kind + who_log_p)
    return _masked_mean(loss_per_parent, supervised)


def child_config_loss(
    config_logits: torch.Tensor,
    config_mask: torch.Tensor,
    config_child1: torch.Tensor,
    config_child2: torch.Tensor,
    null_logits: torch.Tensor,
    child_parent: torch.Tensor,
    child_null: torch.Tensor,
    child_mask: torch.Tensor,
) -> torch.Tensor:
    """Child-side ownership loss over all claiming configs plus operational null."""
    if config_logits.ndim != 3:
        raise ValueError(f"config_logits must be 3-D, got {config_logits.shape}")
    batch, n_src, _ = config_logits.shape
    if null_logits.ndim != 2 or null_logits.shape[0] != batch:
        raise ValueError(f"null_logits must have shape (B, N_child), got {null_logits.shape}")
    expected_child_shape = null_logits.shape
    for name, value in (
        ("config_mask", config_mask),
        ("config_child1", config_child1),
        ("config_child2", config_child2),
    ):
        if value.shape != config_logits.shape:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} does not match config_logits {tuple(config_logits.shape)}"
            )
    for name, value in (("child_parent", child_parent), ("child_null", child_null), ("child_mask", child_mask)):
        if value.shape != expected_child_shape:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} does not match null_logits {tuple(expected_child_shape)}"
            )
    n_dst = null_logits.shape[1]
    n_cfg = config_logits.shape[-1]
    child_mask_b = child_mask.bool()
    child_null_b = child_null.bool()
    unlabeled = child_mask_b & ~child_null_b
    bad_parent = unlabeled & ((child_parent < 0) | (child_parent >= n_src))
    if bool(bad_parent.any()):
        raise ValueError("child ownership target has neither a valid parent nor null")
    if n_src == 0 or n_dst == 0 or n_cfg == 0:
        return config_logits.sum() * 0.0 + null_logits.sum() * 0.0
    flat_logits = config_logits.reshape(batch, -1)
    flat_mask = config_mask.reshape(batch, -1)
    flat_c1 = config_child1.reshape(batch, -1)
    flat_c2 = config_child2.reshape(batch, -1)
    claim_lse = _masked_scatter_logsumexp(
        torch.cat([flat_logits, flat_logits], dim=1),
        torch.cat([flat_c1, flat_c2], dim=1),
        n_dst,
        torch.cat([flat_mask, flat_mask], dim=1),
    )
    denom = torch.logaddexp(claim_lse, null_logits)
    parent = child_parent.clamp(min=0)
    parent_idx = parent.unsqueeze(-1).expand(batch, n_dst, n_cfg)
    src_logits = config_logits.gather(1, parent_idx)
    src_mask = config_mask.gather(1, parent_idx)
    src_c1 = config_child1.gather(1, parent_idx)
    src_c2 = config_child2.gather(1, parent_idx)
    child_ids = torch.arange(n_dst, device=config_logits.device).view(1, n_dst, 1)
    src_claims = src_mask & ((src_c1 == child_ids) | (src_c2 == child_ids))
    covered = src_claims.any(dim=-1)
    masked_src_logits = src_logits.masked_fill(~src_claims, float("-inf"))
    safe_src_logits = torch.where(covered.unsqueeze(-1), masked_src_logits, torch.zeros_like(masked_src_logits))
    num_parent = torch.logsumexp(safe_src_logits, dim=-1)
    numerator = torch.where(child_null_b, null_logits, num_parent)
    valid = child_mask_b & (child_null_b | covered)
    return _masked_mean(denom - numerator, valid)


def compute_batch_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask_t: torch.Tensor,
    mask_t1: torch.Tensor,
    support_mask: torch.Tensor | None = None,
    birth_logits: torch.Tensor | None = None,
    birth_target: torch.Tensor | None = None,
    kind: str = "ce",
    neg_weight: float = 1.0,
    match_t: torch.Tensor | None = None,
    match_t1: torch.Tensor | None = None,
    sib_weight: float = 0.0,
    sib_bounded: bool = False,
    jaccard_weight: float = 0.0,
    matched_t: torch.Tensor | None = None,
    matched_t1: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
    div_weight: float = 1.0,
) -> torch.Tensor:
    """Compute loss over a batch by slicing out real (unpadded) regions."""
    B = logits.shape[0]
    losses = []
    if support_mask is not None and bool(((target > 0) & ~support_mask).any()):
        raise ValueError(
            "local candidate support excluded a supervised GT edge; union labels into the train mask (dataset.py / batch_loss) rather than raising support_k"
        )
    n_t, n_t1 = (mask_t.sum(dim=1).tolist(), mask_t1.sum(dim=1).tolist())
    for b in range(B):
        nt, nt1 = (int(n_t[b]), int(n_t1[b]))
        lg = logits[b, :nt, :nt1]
        tg = target[b, :nt, :nt1]
        sm = None if support_mask is None else support_mask[b, :nt, :nt1]
        losses.append(
            compute_loss(
                lg,
                tg,
                support_mask=sm,
            )
        )
    return torch.stack(losses).mean()
