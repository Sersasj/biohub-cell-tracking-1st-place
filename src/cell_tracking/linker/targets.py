from __future__ import annotations
from collections.abc import Iterable, Sequence
import numpy as np
import torch
from cell_tracking.common.config import SCALE as NATIVE_VOXEL_UM
from cell_tracking.linker.device_const import device_const

DEFAULT_MATCH_DISTANCE_UM = 5.0


def match_detections_to_gt(
    det_coords: torch.Tensor,
    gt_coords: torch.Tensor,
    *,
    voxel_size: Sequence[float] | np.ndarray = NATIVE_VOXEL_UM,
    max_match_distance: float = DEFAULT_MATCH_DISTANCE_UM,
    ambiguous_drop_um: float | None = None,
) -> torch.Tensor:
    """Greedy detection→GT match in physical µm."""
    n_det = int(det_coords.shape[0])
    matched = torch.full((n_det,), -1, dtype=torch.long, device=det_coords.device)
    n_gt = int(gt_coords.shape[0])
    if n_det == 0 or n_gt == 0:
        return matched
    vs = device_const(voxel_size, det_coords.dtype, det_coords.device)
    dists = torch.cdist(det_coords * vs, gt_coords * vs)
    gt_taken = torch.zeros(n_gt, dtype=torch.bool, device=det_coords.device)
    if ambiguous_drop_um is not None and ambiguous_drop_um > 0:
        in_r = dists <= max_match_distance
        big = torch.finfo(dists.dtype).max
        masked = dists.masked_fill(~in_r, big)
        top2 = masked.topk(min(2, n_det), dim=0, largest=False).values
        if top2.shape[0] == 2:
            ambiguous = (top2[1] - top2[0] < float(ambiguous_drop_um)) & in_r.any(0)
        else:
            ambiguous = torch.zeros(n_gt, dtype=torch.bool, device=det_coords.device)
        gt_taken |= ambiguous
    min_d, min_i = dists.min(dim=1)
    order = min_d.argsort()
    for idx in order:
        if min_d[idx] > max_match_distance:
            break
        gi = int(min_i[idx].item())
        if not gt_taken[gi]:
            matched[idx] = gi
            gt_taken[gi] = True
    return matched


def compute_gt_transition_matrix(
    gt_ids_t: np.ndarray, gt_ids_t1: np.ndarray, edges: Iterable[tuple[int, int]]
) -> torch.Tensor:
    """Build a dense GT edge matrix between consecutive frames."""
    t_to_row = {int(nid): i for i, nid in enumerate(gt_ids_t)}
    t1_to_col = {int(nid): i for i, nid in enumerate(gt_ids_t1)}
    matrix = torch.zeros(len(gt_ids_t), len(gt_ids_t1), dtype=torch.float32)
    for source_id, target_id in edges:
        row = t_to_row.get(int(source_id))
        col = t1_to_col.get(int(target_id))
        if row is not None and col is not None:
            matrix[row, col] = 1.0
    return matrix


def build_birth_targets(match_t1: torch.Tensor, gt_has_parent: np.ndarray) -> torch.Tensor:
    """``(n_det_t1,)`` 1.0 where a detection matched a GT node with **no** parent."""
    n = int(match_t1.shape[0])
    out = torch.zeros(n, dtype=torch.float32, device=match_t1.device)
    if n == 0 or len(gt_has_parent) == 0:
        return out
    has_parent = torch.as_tensor(np.asarray(gt_has_parent, bool), device=match_t1.device)
    valid = match_t1 >= 0
    if not bool(valid.any()):
        return out
    idx = match_t1.clamp(min=0)
    out[valid] = (~has_parent[idx[valid]]).float()
    return out


def gt_nodes_with_parent(
    gt_ids_t1: np.ndarray, edges_t_to_t1: Iterable[tuple[int, int]], visible_src_ids: Iterable[int] | None = None
) -> np.ndarray:
    """Boolean over ``gt_ids_t1``: does this GT node have an incoming edge from *t*?"""
    with_parent = {int(dst) for _src, dst in edges_t_to_t1}
    if visible_src_ids is not None:
        visible = {int(v) for v in visible_src_ids}
        with_parent = {int(dst) for src, dst in edges_t_to_t1 if int(src) in visible}
    return np.array([int(nid) in with_parent for nid in gt_ids_t1], dtype=bool)


def build_matched_edge_targets(
    match_t: list[torch.Tensor] | torch.Tensor,
    match_t1: list[torch.Tensor] | torch.Tensor,
    gt_target: torch.Tensor,
    max_det_t: int | None = None,
    max_det_t1: int | None = None,
) -> torch.Tensor:
    """Build ``(B, max_det_t, max_det_t1)`` edge targets via vectorised indexing."""
    if isinstance(match_t, torch.Tensor):
        match_t = [match_t]
        match_t1 = [match_t1]
        squeeze = True
    else:
        squeeze = False
    B = gt_target.shape[0]
    device = gt_target.device
    if max_det_t is None:
        max_det_t = max(int(m.shape[0]) for m in match_t)
    if max_det_t1 is None:
        max_det_t1 = max(int(m.shape[0]) for m in match_t1)
    target = torch.zeros(B, max_det_t, max_det_t1, device=device)
    for b in range(B):
        mt = match_t[b]
        mt1 = match_t1[b]
        gt_trans = gt_target[b]
        n_t, n_t1 = (mt.shape[0], mt1.shape[0])
        if n_t == 0 or n_t1 == 0:
            continue
        if gt_trans.shape[0] == 0 or gt_trans.shape[1] == 0:
            continue
        valid_t = mt >= 0
        valid_t1 = mt1 >= 0
        valid_mask = valid_t.unsqueeze(1) & valid_t1.unsqueeze(0)
        safe_t = mt.clamp(min=0)
        safe_t1 = mt1.clamp(min=0)
        block = gt_trans[safe_t][:, safe_t1] * valid_mask.float()
        target[b, :n_t, :n_t1] = block
    return target.squeeze(0) if squeeze else target
