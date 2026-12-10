from __future__ import annotations
from collections import defaultdict
from collections.abc import Iterable
import numpy as np


def build_config_supervision(
    match_t,
    match_t1,
    gt_ids_t: np.ndarray,
    gt_ids_t1: np.ndarray,
    gt_edges: Iterable[tuple[int, int]],
    *,
    gap: int,
    orphan_as_null: bool = False,
    kind_tolerant_ids: Iterable[int] = (),
    supervise_gap: bool = False,
) -> dict[str, np.ndarray]:
    """Build targets for the categorical empty/singleton/fork head."""
    if int(gap) != 1 and (not supervise_gap):
        n_src = len(match_t)
        n_dst = len(match_t1)
        return {
            "parent_kind": np.zeros(n_src, dtype=np.int64),
            "parent_child1": np.full(n_src, -1, dtype=np.int64),
            "parent_child2": np.full(n_src, -1, dtype=np.int64),
            "parent_mask": np.zeros(n_src, dtype=bool),
            "parent_kind_weight": np.ones(n_src, dtype=np.float32),
            "child_parent": np.full(n_dst, -1, dtype=np.int64),
            "child_null": np.zeros(n_dst, dtype=bool),
            "child_mask": np.zeros(n_dst, dtype=bool),
            "forbidden_child": np.zeros((n_src, n_dst), dtype=bool),
        }
    source_match = np.asarray(
        match_t.detach().cpu() if hasattr(match_t, "detach") else match_t, dtype=np.int64
    ).reshape(-1)
    child_match = np.asarray(
        match_t1.detach().cpu() if hasattr(match_t1, "detach") else match_t1, dtype=np.int64
    ).reshape(-1)
    source_ids = np.asarray(gt_ids_t, dtype=np.int64).reshape(-1)
    child_ids = np.asarray(gt_ids_t1, dtype=np.int64).reshape(-1)
    parent_by_child: dict[int, int] = {}
    children_by_parent: dict[int, list[int]] = defaultdict(list)
    for parent, child in gt_edges:
        parent_i, child_i = (int(parent), int(child))
        parent_by_child[child_i] = parent_i
        children_by_parent[parent_i].append(child_i)
    source_gt = np.full(len(source_match), -1, dtype=np.int64)
    valid_source = (source_match >= 0) & (source_match < len(source_ids))
    source_gt[valid_source] = source_ids[source_match[valid_source]]
    child_parent_gt: list[int | None] = [None] * len(child_match)
    for j, gt_index in enumerate(child_match):
        if 0 <= gt_index < len(child_ids):
            child_parent_gt[j] = parent_by_child.get(int(child_ids[gt_index]))
    source_index_by_gt = {int(gt_id): i for i, gt_id in enumerate(source_gt) if gt_id >= 0}
    parent_kind = np.zeros(len(source_match), dtype=np.int64)
    parent_child1 = np.full(len(source_match), -1, dtype=np.int64)
    parent_child2 = np.full(len(source_match), -1, dtype=np.int64)
    parent_mask = np.zeros(len(source_match), dtype=bool)
    parent_kind_weight = np.ones(len(source_match), dtype=np.float32)
    tolerant = {int(i) for i in kind_tolerant_ids}
    for i, parent_id in enumerate(source_gt):
        if parent_id < 0:
            continue
        true_children = sorted(children_by_parent.get(int(parent_id), ()))
        visible_children = [j for j, child_parent in enumerate(child_parent_gt) if child_parent == int(parent_id)]
        if len(true_children) == 1 and len(visible_children) == 1:
            parent_kind[i] = 1
            parent_child1[i] = visible_children[0]
            parent_mask[i] = True
            if int(parent_id) in tolerant:
                parent_kind_weight[i] = 0.0
        elif len(true_children) == 2 and len(visible_children) == 2:
            parent_kind[i] = 2
            parent_child1[i], parent_child2[i] = sorted(visible_children)
            parent_mask[i] = True
    child_parent = np.full(len(child_match), -1, dtype=np.int64)
    child_null = np.zeros(len(child_match), dtype=bool)
    child_mask = np.zeros(len(child_match), dtype=bool)
    for j, parent_id in enumerate(child_parent_gt):
        if parent_id is None:
            if 0 <= child_match[j] < len(child_ids):
                child_null[j] = True
                child_mask[j] = True
            continue
        source_i = source_index_by_gt.get(int(parent_id))
        if source_i is not None:
            child_parent[j] = source_i
            child_mask[j] = True
        elif orphan_as_null:
            child_null[j] = True
            child_mask[j] = True
    owned_by = np.array([-1 if p is None else int(p) for p in child_parent_gt], dtype=np.int64).reshape(1, -1)
    known = np.array([p is not None for p in child_parent_gt], dtype=bool).reshape(1, -1)
    forbidden_child = (~parent_mask).reshape(-1, 1) & (
        child_null.reshape(1, -1) | known & (owned_by != source_gt.reshape(-1, 1))
    )
    return {
        "parent_kind": parent_kind,
        "parent_child1": parent_child1,
        "parent_child2": parent_child2,
        "parent_mask": parent_mask,
        "parent_kind_weight": parent_kind_weight,
        "child_parent": child_parent,
        "child_null": child_null,
        "child_mask": child_mask,
        "forbidden_child": forbidden_child,
    }
