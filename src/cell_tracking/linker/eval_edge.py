from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from cell_tracking.common.config import SCALE as NATIVE_VOXEL_UM
from cell_tracking.linker.targets import DEFAULT_MATCH_DISTANCE_UM, match_detections_to_gt
from cell_tracking.linker.cache import list_cached_frames, read_frame_cache


def gt_frame_nodes(gt_graph, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(node_ids, coords_native ZYX)`` for GT nodes at frame *t*."""
    mask = gt_graph.node_t == int(t)
    ids = np.asarray(gt_graph.node_ids[mask], dtype=np.int64)
    coords = np.column_stack([gt_graph.node_z[mask], gt_graph.node_y[mask], gt_graph.node_x[mask]]).astype(np.float64)
    return (ids, coords)


def node_recall_at_match_radius(
    det_coords_by_frame: list[np.ndarray],
    gt_graph,
    *,
    voxel_size=NATIVE_VOXEL_UM,
    max_match_distance: float = DEFAULT_MATCH_DISTANCE_UM,
    device: str | torch.device = "cpu",
) -> float:
    """Fraction of GT nodes matched by detections within *max_match_distance* µm."""
    dev = torch.device(device)
    n_gt = 0
    n_matched = 0
    for t, det in enumerate(det_coords_by_frame):
        gt_ids, gt_coords = gt_frame_nodes(gt_graph, t)
        if len(gt_ids) == 0:
            continue
        n_gt += len(gt_ids)
        det_t = torch.from_numpy(np.asarray(det, dtype=np.float32)).to(dev)
        gt_t = torch.from_numpy(np.asarray(gt_coords, dtype=np.float32)).to(dev)
        matches = match_detections_to_gt(det_t, gt_t, voxel_size=voxel_size, max_match_distance=max_match_distance)
        n_matched += int((matches >= 0).sum().item())
    return n_matched / n_gt if n_gt > 0 else float("nan")


def preflight_node_recall_cache(
    cache_dir: Path | str,
    data_dir: Path | str,
    movies: list[str],
    *,
    max_match_distance: float = DEFAULT_MATCH_DISTANCE_UM,
    device: str | torch.device = "cpu",
) -> float:
    """Mean node recall @ match radius across movies (cached detections only)."""
    from cell_tracking.common import tracks as B

    recalls: list[float] = []
    for movie in movies:
        paths = list_cached_frames(cache_dir, movie)
        if not paths:
            continue
        gt = B.read_geff(str(Path(data_dir) / f"{movie}.geff"))
        frames = [np.asarray(read_frame_cache(p)["coords_native"], dtype=np.float64) for p in paths]
        r = node_recall_at_match_radius(frames, gt, max_match_distance=max_match_distance, device=device)
        if r == r:
            recalls.append(r)
    return float(np.mean(recalls)) if recalls else float("nan")
