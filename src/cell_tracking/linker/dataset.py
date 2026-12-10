from __future__ import annotations
from collections.abc import Sequence
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from cell_tracking.common.config import SCALE as NATIVE_VOXEL_UM
from cell_tracking.common import tracks as B
from cell_tracking.linker.cache import list_cached_frames, read_frame_cache
from cell_tracking.linker.features import drop_time_columns
from cell_tracking.linker.fork import build_config_supervision
from cell_tracking.linker.intensity import INTENSITY_NORM_KEY, INTENSITY_RAW_SUM_KEY, attach_intensity_from_dir
from cell_tracking.linker.occupancy import (
    occupancy_frame_path,
    occupancy_pair_arrays,
    pad_occupancy_child_dim,
    fork_occupancy_from_pair,
    read_occupancy_frame,
)
from cell_tracking.linker.motion import incoming_velocity, local_tissue_flow
from cell_tracking.linker.soon_cache import SOON_ALL_KEY, SOON_HIDDEN_KEY, SISTER_PAD_KEY, attach_soon_from_dir
from cell_tracking.linker.support import candidate_mask, prune_cache_frame
from cell_tracking.linker.targets import (
    DEFAULT_MATCH_DISTANCE_UM,
    build_birth_targets,
    build_matched_edge_targets,
    compute_gt_transition_matrix,
    gt_nodes_with_parent,
    match_detections_to_gt,
)


def _gt_nodes_at_frame(gt_graph, t: int) -> tuple[np.ndarray, np.ndarray]:
    mask = gt_graph.node_t == int(t)
    ids = np.asarray(gt_graph.node_ids[mask], dtype=np.int64)
    coords = np.column_stack([gt_graph.node_z[mask], gt_graph.node_y[mask], gt_graph.node_x[mask]]).astype(np.float64)
    return (ids, coords)


def _gt_successor_map(gt_graph) -> dict[int, list[int]]:
    """Single-frame successor map ``{src_id: [dst_id, ...]}`` of a geff graph."""
    coords = gt_graph.coords_by_id()
    succ: dict[int, list[int]] = {}
    for src, dst in np.asarray(gt_graph.edges).reshape(-1, 2):
        (src, dst) = (int(src), int(dst))
        (cs, cd) = (coords.get(src), coords.get(dst))
        if cs is None or cd is None:
            continue
        if int(cd[0]) - int(cs[0]) == 1:
            succ.setdefault(src, []).append(dst)
    return succ


def _descendants(succ: dict[int, list[int]], node: int, gap: int) -> set[int]:
    """GT ids reachable from ``node`` in exactly ``gap`` single-frame steps."""
    frontier = {int(node)}
    for _ in range(int(gap)):
        frontier = {d for s in frontier for d in succ.get(s, ())}
    return frontier


def _kind_tolerant_ids(
    gt_graph,
    t: int,
    gap: int,
    *,
    matched_gt_t: set[int],
    matched_gt_t1: set[int],
    unmatched_um_t1: np.ndarray,
    voxel_size,
    max_match_distance: float,
) -> set[int]:
    """GT ids on frame ``t`` whose singleton kind term is not supervised."""
    coords = gt_graph.coords_by_id()
    succ = _gt_successor_map(gt_graph)
    pred = {d: s for (s, ds) in succ.items() for d in ds}
    scale = np.asarray(voxel_size, dtype=np.float64)
    unmatched_um_t1 = np.asarray(unmatched_um_t1, dtype=np.float64).reshape(-1, 3)
    tolerant: set[int] = set()
    for node in (int(i) for (i, c) in coords.items() if int(c[0]) == int(t)):
        children = _descendants(succ, node, gap)
        if len(children) == 1 and len(unmatched_um_t1):
            daughters = _descendants(succ, next(iter(children)), gap)
            if len(daughters) >= 2:
                d_um = np.array([coords[d][1:] for d in daughters], dtype=np.float64) * scale
                dist = np.linalg.norm(d_um[:, None, :] - unmatched_um_t1[None, :, :], axis=-1)
                if (dist <= max_match_distance).any():
                    tolerant.add(node)
                    continue
        ancestor = node
        for _ in range(int(gap)):
            ancestor = pred.get(ancestor)
            if ancestor is None:
                break
        if ancestor is None:
            continue
        sisters = _descendants(succ, ancestor, gap) - {node}
        if (
            sisters
            and (not sisters & matched_gt_t)
            and any(_descendants(succ, s, gap) & matched_gt_t1 for s in sisters)
        ):
            tolerant.add(node)
    return tolerant


def _gt_nodes_at(gt_graph) -> dict[int, list[int]]:
    """GT node ids grouped by frame index."""
    by_t: dict[int, list[int]] = {}
    for i, c in gt_graph.coords_by_id().items():
        by_t.setdefault(int(c[0]), []).append(int(i))
    return by_t


def _gt_edges_t_to_t1(gt_graph, t: int, gap: int = 1) -> list[tuple[int, int]]:
    """GT edges from frame ``t`` to frame ``t + gap``."""
    gap = int(gap)
    if gap < 1:
        raise ValueError(f"gap must be >= 1, got {gap}")
    coords = gt_graph.coords_by_id()
    succ = _gt_successor_map(gt_graph)
    edges: list[tuple[int, int]] = []
    for src in (int(i) for (i, c) in coords.items() if int(c[0]) == int(t)):
        frontier = {src}
        for _ in range(gap):
            frontier = {d for s in frontier for d in succ.get(s, ())}
            if not frontier:
                break
        edges.extend((src, d) for d in sorted(frontier))
    return edges


class FramePairDataset(Dataset):
    def __init__(
        self,
        cache_dir: Path | str,
        data_dir: Path | str,
        movies: list[str] | None = None,
        *,
        max_match_distance: float = DEFAULT_MATCH_DISTANCE_UM,
        voxel_size=None,
        support_radius_um: float = 30.0,
        support_k: int = 16,
        fork_max_children: int = 32,
        fork_negatives_per_source: int = 16,
        gaps: Sequence[int] = (1,),
        gap_weights: Sequence[float] | None = None,
        gap_mode: str = "replace",
        seed: int = 0,
        flow_k: int = 20,
        oversample_divisions: int = 1,
        fork_gap_supervision: bool = False,
        soon_dir: Path | str | None = None,
        intensity_dir: Path | str | None = None,
        occupancy_dir: Path | str | None = None,
        occupancy_division_dir: Path | str | None = None,
        fork_kind_unwarp: bool = False,
    ):
        self.cache_dir = Path(cache_dir)
        self.data_dir = Path(data_dir)
        self.max_match_distance = float(max_match_distance)
        self.min_prob = float(0.0)
        self.include_geom = bool(True)
        self.support_mode = str("local")
        self.support_radius_um = float(support_radius_um)
        self.support_k = int(support_k)
        if self.support_radius_um < 0:
            raise ValueError(f"support_radius_um must be >= 0, got {support_radius_um}")
        if self.support_k < 0:
            raise ValueError(f"support_k must be >= 0, got {support_k}")
        if self.support_radius_um <= 0 and self.support_k <= 0:
            raise ValueError("local support needs support_radius_um > 0 or support_k > 0")
        self.fork_head = bool(True)
        self.fork_max_children = int(fork_max_children)
        self.fork_negatives_per_source = int(fork_negatives_per_source)
        self.soon_dir = None if soon_dir is None else Path(soon_dir)
        self.soon_fork = bool(True)
        self.soon_hidden = bool(False)
        self.soon_hidden_two_role = bool(False)
        if self.soon_dir is None:
            raise ValueError("soon_fork requires soon_dir")
        self.soon_jitter = float(0.0)
        self.soon_temporal = bool(False)
        self.intensity_dir = None if intensity_dir is None else Path(intensity_dir)
        self.occupancy_dir = None if occupancy_dir is None else Path(occupancy_dir)
        self.occupancy_division_dir = None if occupancy_division_dir is None else Path(occupancy_division_dir)
        self.edge_context_pool = bool(False)
        self.sister_dir = None
        if self.fork_max_children < 0:
            raise ValueError(f"fork_max_children must be >= 0, got {fork_max_children}")
        if self.fork_negatives_per_source < 0:
            raise ValueError(f"fork_negatives_per_source must be >= 0, got {fork_negatives_per_source}")
        self.ambiguous_drop_um = None
        self.voxel_size = NATIVE_VOXEL_UM if voxel_size is None else voxel_size
        self._gt_cache: dict[str, object] = {}
        (lo, hi) = (float((0.0, 0.0)[0]), float((0.0, 0.0)[1]))
        if lo < 0 or hi < lo:
            raise ValueError(f"node_dropout must be (lo, hi) with 0 <= lo <= hi, got {(0.0, 0.0)}")
        self.node_dropout = (lo, hi)
        self._epoch = 0
        self.flow_kind = str("local_c2f")
        self.flow_k = int(flow_k)
        p = float(0.0)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"hardneg_p must be in [0, 1], got {0.0}")
        (lo_um, hi_um) = (float((1.0, 3.0)[0]), float((1.0, 3.0)[1]))
        if lo_um < 0 or hi_um < lo_um:
            raise ValueError(f"hardneg_um must be (lo, hi) with 0 <= lo <= hi, got {(1.0, 3.0)}")
        self.hardneg_p = p
        self.hardneg_um = (lo_um, hi_um)
        self.orphan_as_birth = bool(False)
        w = float(1.0)
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"frozen_weight must be in [0, 1], got {1.0}")
        self.frozen_weight = w
        self.jitter_um = float(0.0)
        k = int(oversample_divisions)
        if k < 1:
            raise ValueError(f"oversample_divisions must be >= 1, got {k}")
        self.oversample_divisions = k
        self._division_pairs: set[tuple[str, int, int]] = set()
        self.fork_kind_unwarp = bool(fork_kind_unwarp)
        self.fork_kind_tolerance = bool(True)
        self.fork_gap_supervision = bool(fork_gap_supervision)
        if gap_mode not in ("replace", "append"):
            raise ValueError(f"gap_mode must be 'replace' or 'append', got {gap_mode!r}")
        self.gaps = tuple(int(g) for g in gaps)
        if not self.gaps or any(g < 1 for g in self.gaps):
            raise ValueError(f"gaps must be a non-empty sequence of ints >= 1, got {gaps}")
        if gap_weights is None:
            w = np.ones(len(self.gaps), dtype=np.float64)
        else:
            w = np.asarray(gap_weights, dtype=np.float64)
            if w.shape != (len(self.gaps),):
                raise ValueError(f"gap_weights has {(w.shape[0] if w.ndim else 0)} entries for {len(self.gaps)} gaps")
            if (w < 0).any() or not w.sum():
                raise ValueError(f"gap_weights must be non-negative and sum > 0, got {gap_weights}")
        if gap_mode == "append":
            if (w > 1).any():
                raise ValueError(
                    f"under gap_mode='append' each gap_weight is a probability in [0, 1], got {gap_weights}"
                )
            self.gap_weights = tuple(w.tolist())
        else:
            self.gap_weights = tuple((w / w.sum()).tolist())
        self.gap_mode = gap_mode
        self.seed = int(seed)
        if movies is None:
            movies = sorted(p.name for p in self.cache_dir.iterdir() if p.is_dir())
        self._frames = {m: list_cached_frames(self.cache_dir, m) for m in movies}
        self.pairs: list[tuple[str, int, Path, Path, Path | None, int]] = []
        self.resample(0)

    def set_epoch(self, epoch: int) -> None:
        """Advance the per-sample RNG epoch without rebuilding the pair list."""
        self._epoch = int(epoch)

    def resample(self, epoch: int = 0) -> None:
        """Rebuild the pair list for `epoch`. Call at the top of each epoch to augment."""
        self._epoch = int(epoch)
        rng = np.random.default_rng((self.seed, int(epoch)))
        pairs: list[tuple[str, int, Path, Path, Path | None, int]] = []

        def add(movie, paths, t, gap):
            pairs.append((movie, t, paths[t], paths[t + gap], paths[t - gap] if t - gap >= 0 else None, gap))

        extra = [(i, g) for (i, g) in enumerate(self.gaps) if g != 1]
        for movie, paths in self._frames.items():
            n = len(paths)
            for t in range(n - 1):
                if self.gap_mode == "replace":
                    ok = [i for (i, g) in enumerate(self.gaps) if t + g < n]
                    if not ok:
                        continue
                    p = np.array([self.gap_weights[i] for i in ok], dtype=np.float64)
                    if not p.sum():
                        continue
                    add(movie, paths, t, self.gaps[ok[int(rng.choice(len(ok), p=p / p.sum()))]])
                else:
                    if 1 in self.gaps:
                        add(movie, paths, t, 1)
                    for i, g in extra:
                        if t + g < n and rng.random() < self.gap_weights[i]:
                            add(movie, paths, t, g)
        if self.oversample_divisions > 1:
            succ_by_movie: dict[str, tuple[dict[int, list[int]], dict[int, list[int]]]] = {}

            def _is_division(movie: str, t: int, gap: int) -> bool:
                hit = succ_by_movie.get(movie)
                if hit is None:
                    gt = self._read_gt(movie)
                    hit = (_gt_successor_map(gt), _gt_nodes_at(gt))
                    succ_by_movie[movie] = hit
                (succ, nodes_t) = hit
                for src in nodes_t.get(t, ()):
                    frontier = {src}
                    for _ in range(gap):
                        frontier = {d for s in frontier for d in succ.get(s, ())}
                        if not frontier:
                            break
                    if len(frontier) >= 2:
                        return True
                return False

            n_div = 0
            extra = []
            for rec in pairs:
                if _is_division(rec[0], rec[1], rec[5]):
                    n_div += 1
                    self._division_pairs.add((rec[0], rec[1], rec[5]))
                    extra.extend([rec] * (self.oversample_divisions - 1))
            pairs.extend(extra)
            print(
                f"[dataset] oversample_divisions={self.oversample_divisions}: {n_div} division pairs x{self.oversample_divisions} -> {len(pairs)} samples (was {len(pairs) - len(extra)})",
                flush=True,
            )
        self.pairs = pairs

    @staticmethod
    def _dropout_mask(rng: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
        """Bool keep-mask over `n` nodes at a per-call rate drawn uniformly from [lo, hi]."""
        if n == 0:
            return np.zeros(0, dtype=bool)
        rate = rng.uniform(lo, hi)
        keep = rng.random(n) >= rate
        if not keep.any():
            keep[rng.integers(n)] = True
        return keep

    def _read_gt(self, movie: str):
        if movie not in self._gt_cache:
            self._gt_cache[movie] = B.read_geff(str(self.data_dir / f"{movie}.geff"))
        return self._gt_cache[movie]

    def _load_occupancy_pair(self, root, movie, t, gap):
        """Read two occupancy sidecar frames; raise if either is missing."""
        occ0 = read_occupancy_frame(occupancy_frame_path(root, movie, t))
        occ1 = read_occupancy_frame(occupancy_frame_path(root, movie, t + gap))
        if occ0 is None or occ1 is None:
            missing = occupancy_frame_path(root, movie, t if occ0 is None else t + gap)
            raise FileNotFoundError(f"no occupancy sidecar at {missing}")
        return (occ0, occ1)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int, _retries: int = 0) -> dict[str, torch.Tensor | str | int]:
        (movie, t, path_t, path_t1, path_prev, gap) = self.pairs[idx]
        (raw0, raw1) = (read_frame_cache(path_t), read_frame_cache(path_t1))
        if self.soon_dir is not None:
            raw0 = attach_soon_from_dir(raw0, self.soon_dir, movie, with_hidden=False, with_hidden_pred=False)
            raw1 = attach_soon_from_dir(raw1, self.soon_dir, movie, with_hidden=False, with_hidden_pred=False)
        if self.intensity_dir is not None:
            try:
                raw0 = attach_intensity_from_dir(raw0, self.intensity_dir, movie)
                raw1 = attach_intensity_from_dir(raw1, self.intensity_dir, movie)
            except ValueError as e:
                if _retries >= 8:
                    raise
                import logging

                logging.getLogger(__name__).warning(
                    "skipping bad intensity-aligned pair movie=%s t=%s: %s", movie, t, e
                )
                return self.__getitem__((idx + 1) % len(self), _retries=_retries + 1)
        occ0 = occ1 = None
        occ_div0 = occ_div1 = None
        if self.occupancy_dir is not None:
            try:
                (occ0, occ1) = self._load_occupancy_pair(self.occupancy_dir, movie, t, gap)
            except (ValueError, FileNotFoundError) as e:
                if _retries >= 8:
                    raise
                import logging

                logging.getLogger(__name__).warning(
                    "skipping bad occupancy-aligned pair movie=%s t=%s: %s", movie, t, e
                )
                return self.__getitem__((idx + 1) % len(self), _retries=_retries + 1)
        if self.occupancy_division_dir is not None:
            try:
                (occ_div0, occ_div1) = self._load_occupancy_pair(self.occupancy_division_dir, movie, t, gap)
            except (ValueError, FileNotFoundError) as e:
                if _retries >= 8:
                    raise
                import logging

                logging.getLogger(__name__).warning(
                    "skipping bad occupancy-division pair movie=%s t=%s: %s", movie, t, e
                )
                return self.__getitem__((idx + 1) % len(self), _retries=_retries + 1)
        c0 = prune_cache_frame(raw0, 0.0, include_geom=True)
        c1 = prune_cache_frame(raw1, 0.0, include_geom=True)
        soon0 = None if SOON_ALL_KEY not in c0 else np.asarray(c0[SOON_ALL_KEY], np.float32)
        soon1 = None if SOON_ALL_KEY not in c1 else np.asarray(c1[SOON_ALL_KEY], np.float32)
        int0 = None if INTENSITY_NORM_KEY not in c0 else np.asarray(c0[INTENSITY_NORM_KEY], np.float32)
        int1 = None if INTENSITY_NORM_KEY not in c1 else np.asarray(c1[INTENSITY_NORM_KEY], np.float32)
        intsum0 = None if INTENSITY_RAW_SUM_KEY not in c0 else np.asarray(c0[INTENSITY_RAW_SUM_KEY], np.float32)
        intsum1 = None if INTENSITY_RAW_SUM_KEY not in c1 else np.asarray(c1[INTENSITY_RAW_SUM_KEY], np.float32)
        t_key = SOON_HIDDEN_KEY
        hid0 = None if t_key not in c0 else np.asarray(c0[t_key], np.float32)
        hid1 = None if SOON_HIDDEN_KEY not in c1 else np.asarray(c1[SOON_HIDDEN_KEY], np.float32)
        prev_coords = None
        if path_prev is not None:
            prev_coords = np.asarray(
                prune_cache_frame(read_frame_cache(path_prev), 0.0, include_geom=True)["coords_native"],
                dtype=np.float64,
            )
        f0 = np.asarray(c0["feats"], dtype=np.float32)
        f1 = np.asarray(c1["feats"], dtype=np.float32)
        (f0, f1) = (drop_time_columns(f0), drop_time_columns(f1))
        coords0_np = np.asarray(c0["coords_native"], dtype=np.float64)
        coords1_np = np.asarray(c1["coords_native"], dtype=np.float64)
        vol0_np = np.asarray(c0["volumes"], dtype=np.float64)
        vol1_np = np.asarray(c1["volumes"], dtype=np.float64)
        (lo, hi) = (0.0, 0.0)
        if hi > 0:
            rng = np.random.default_rng((self.seed, self._epoch, idx))
            keep0 = self._dropout_mask(rng, len(f0), lo, hi)
            keep1 = self._dropout_mask(rng, len(f1), lo, hi)
            (f0, coords0_np, vol0_np) = (f0[keep0], coords0_np[keep0], vol0_np[keep0])
            (f1, coords1_np, vol1_np) = (f1[keep1], coords1_np[keep1], vol1_np[keep1])
            if soon0 is not None:
                (soon0, soon1) = (soon0[keep0], soon1[keep1])
            if int0 is not None:
                (int0, int1) = (int0[keep0], int1[keep1])
            if intsum0 is not None:
                (intsum0, intsum1) = (intsum0[keep0], intsum1[keep1])
            if hid0 is not None:
                (hid0, hid1) = (hid0[keep0], hid1[keep1])
        feat_t = torch.from_numpy(f0)
        feat_t1 = torch.from_numpy(f1)
        coords_t = torch.from_numpy(coords0_np.astype(np.float32))
        coords_t1 = torch.from_numpy(coords1_np.astype(np.float32))
        vol_t = torch.from_numpy(vol0_np.astype(np.float32))
        vol_t1 = torch.from_numpy(vol1_np.astype(np.float32))
        (vel_np, has_np) = incoming_velocity(coords0_np, prev_coords, voxel_size=self.voxel_size)
        vel_t = torch.from_numpy(np.concatenate([vel_np, has_np[:, None].astype(np.float64)], axis=1)).float()
        flow_t = torch.from_numpy(
            local_tissue_flow(coords0_np, coords1_np, voxel_size=self.voxel_size, k=self.flow_k, kind=self.flow_kind)
        ).float()
        gt = self._read_gt(movie)
        (gt_ids_t, gt_coords_t) = _gt_nodes_at_frame(gt, t)
        (gt_ids_t1, gt_coords_t1) = _gt_nodes_at_frame(gt, t + gap)
        gt_edges = _gt_edges_t_to_t1(gt, t, gap)
        gt_trans = compute_gt_transition_matrix(gt_ids_t, gt_ids_t1, gt_edges)
        match_t = match_detections_to_gt(
            coords_t,
            torch.from_numpy(gt_coords_t.astype(np.float32)),
            voxel_size=self.voxel_size,
            max_match_distance=self.max_match_distance,
            ambiguous_drop_um=None,
        )
        match_t1 = match_detections_to_gt(
            coords_t1,
            torch.from_numpy(gt_coords_t1.astype(np.float32)),
            voxel_size=self.voxel_size,
            max_match_distance=self.max_match_distance,
            ambiguous_drop_um=None,
        )
        target = build_matched_edge_targets(match_t, match_t1, gt_trans.unsqueeze(0))
        kind_tolerant_ids = self._kind_tolerant(gt, t, gap, match_t, match_t1, gt_ids_t, gt_ids_t1, coords_t1)
        visible_src = None
        birth_target = build_birth_targets(
            match_t1, gt_nodes_with_parent(gt_ids_t1, gt_edges, visible_src_ids=visible_src)
        )
        matched_t = match_t >= 0
        matched_t1 = match_t1 >= 0
        occ_arr = None
        occ_fork_arr = None
        if self.occupancy_dir is not None:
            occ_arr = occupancy_pair_arrays(occ0, occ1, coords0_np, coords1_np, gap=gap)
        if self.occupancy_division_dir is not None:
            occ_fork_arr = occupancy_pair_arrays(occ_div0, occ_div1, coords0_np, coords1_np, gap=gap)
        coords1_np = coords_t1.numpy().astype(np.float64, copy=False)
        if occ_arr is not None:
            pad_occupancy_child_dim(occ_arr, int(coords1_np.shape[0]))
        if occ_fork_arr is not None:
            pad_occupancy_child_dim(occ_fork_arr, int(coords1_np.shape[0]))
        support_mask = candidate_mask(
            coords0_np, coords1_np, radius_um=self.support_radius_um, rank_k=self.support_k, voxel_size=self.voxel_size
        )
        pos = np.asarray(target) > 0
        if pos.shape != support_mask.shape:
            raise ValueError(f"target shape {tuple(pos.shape)} does not match support {support_mask.shape}")
        support_mask = support_mask | pos
        out = {
            "movie": movie,
            "t": t,
            "gap": gap,
            "feat_t": feat_t,
            "feat_t1": feat_t1,
            "coords_t": coords_t,
            "coords_t1": coords_t1,
            "volumes_t": vol_t,
            "volumes_t1": vol_t1,
            "vel_t": vel_t,
            "flow_t": flow_t,
            "target": target,
            "birth_target": birth_target,
            "matched_t": matched_t,
            "matched_t1": matched_t1,
        }
        if soon0 is not None:
            out["soon_t"] = torch.from_numpy(np.ascontiguousarray(soon0))
            out["soon_t1"] = torch.from_numpy(np.ascontiguousarray(soon1))
        if int0 is not None:
            out["intensity_t"] = torch.from_numpy(np.ascontiguousarray(int0))
            out["intensity_t1"] = torch.from_numpy(np.ascontiguousarray(int1))
        if intsum0 is not None:
            out["intensity_raw_sum_t"] = torch.from_numpy(np.ascontiguousarray(intsum0))
            out["intensity_raw_sum_t1"] = torch.from_numpy(np.ascontiguousarray(intsum1))
        if occ_arr is not None:
            out["occ_next"] = torch.from_numpy(np.ascontiguousarray(occ_arr["occ_next"]))
            out["has_next"] = torch.from_numpy(np.ascontiguousarray(occ_arr["has_next"]))
            out["occ_prev"] = torch.from_numpy(np.ascontiguousarray(occ_arr["occ_prev"]))
            out["has_prev"] = torch.from_numpy(np.ascontiguousarray(occ_arr["has_prev"]))
            out["peak_next"] = torch.from_numpy(np.ascontiguousarray(occ_arr["peak_next"]))
            if "next_maps" in occ_arr:
                out["next_maps"] = torch.from_numpy(np.ascontiguousarray(occ_arr["next_maps"]))
        if occ_fork_arr is not None:
            fork_kw = fork_occupancy_from_pair(occ_fork_arr)
            for key, value in fork_kw.items():
                out[key] = torch.from_numpy(np.ascontiguousarray(value))
        if hid0 is not None:
            out["soon_hidden_t"] = torch.from_numpy(np.ascontiguousarray(hid0))
            out["soon_hidden_t1"] = torch.from_numpy(np.ascontiguousarray(hid1))
        config_targets = build_config_supervision(
            match_t,
            match_t1,
            gt_ids_t,
            gt_ids_t1,
            gt_edges,
            gap=gap,
            orphan_as_null=False,
            kind_tolerant_ids=kind_tolerant_ids,
            supervise_gap=self.fork_gap_supervision,
        )
        if (movie, t, gap) in self._division_pairs:
            config_targets["parent_kind_weight"] /= self.oversample_divisions
        out.update({name: torch.from_numpy(value) for (name, value) in config_targets.items()})
        out["support_mask"] = torch.from_numpy(support_mask)
        return out

    def _kind_tolerant(self, gt, t, gap, match_t, match_t1, gt_ids_t, gt_ids_t1, coords_t1) -> set[int]:
        (m_t, m_t1) = (match_t.numpy(), match_t1.numpy())
        return _kind_tolerant_ids(
            gt,
            t,
            gap,
            matched_gt_t={int(g) for g in gt_ids_t[m_t[m_t >= 0]]},
            matched_gt_t1={int(g) for g in gt_ids_t1[m_t1[m_t1 >= 0]]},
            unmatched_um_t1=coords_t1[m_t1 < 0].numpy() * np.asarray(self.voxel_size),
            voxel_size=self.voxel_size,
            max_match_distance=self.max_match_distance,
        )


def collate_frame_pairs(batch: list[dict]) -> dict[str, torch.Tensor | list]:
    """Pad variable-length node counts to the batch maximum."""
    B = len(batch)
    max_t = max(b["feat_t"].shape[0] for b in batch)
    max_t1 = max(b["feat_t1"].shape[0] for b in batch)
    feat_dim = batch[0]["feat_t"].shape[1]
    feat_t = torch.zeros(B, max_t, feat_dim)
    feat_t1 = torch.zeros(B, max_t1, feat_dim)
    coords_t = torch.zeros(B, max_t, 3)
    coords_t1 = torch.zeros(B, max_t1, 3)
    volumes_t = torch.zeros(B, max_t)
    volumes_t1 = torch.zeros(B, max_t1)
    vel_t = torch.zeros(B, max_t, 4)
    flow_t = torch.zeros(B, max_t, 3)
    target = torch.zeros(B, max_t, max_t1)
    birth_target = torch.zeros(B, max_t1)
    matched_t = torch.zeros(B, max_t, dtype=torch.bool)
    matched_t1 = torch.zeros(B, max_t1, dtype=torch.bool)
    has_fork = any("parent_kind" in sample for sample in batch)
    parent_kind = torch.zeros(B, max_t, dtype=torch.long) if has_fork else None
    parent_child1 = torch.full((B, max_t), -1, dtype=torch.long) if has_fork else None
    parent_child2 = torch.full((B, max_t), -1, dtype=torch.long) if has_fork else None
    parent_mask = torch.zeros(B, max_t, dtype=torch.bool) if has_fork else None
    parent_kind_weight = torch.ones(B, max_t) if has_fork else None
    child_parent = torch.full((B, max_t1), -1, dtype=torch.long) if has_fork else None
    child_null = torch.zeros(B, max_t1, dtype=torch.bool) if has_fork else None
    child_mask = torch.zeros(B, max_t1, dtype=torch.bool) if has_fork else None
    forbidden_child = torch.zeros(B, max_t, max_t1, dtype=torch.bool) if has_fork else None
    has_support = any("support_mask" in sample for sample in batch)
    support_mask = torch.zeros(B, max_t, max_t1, dtype=torch.bool) if has_support else None
    soon_samples = [s for s in batch if "soon_t" in s]
    has_soon = len(soon_samples) > 0
    if has_soon and len(soon_samples) != B:
        raise ValueError(
            "soon_t is present on some but not all samples in the batch -- a mixed sidecar directory would silently pad the missing ones with zeros"
        )
    soon_dim = soon_samples[0]["soon_t"].shape[1] if has_soon else 0
    soon_t = torch.zeros(B, max_t, soon_dim) if has_soon else None
    soon_t1 = torch.zeros(B, max_t1, soon_dim) if has_soon else None
    intensity_samples = [s for s in batch if "intensity_t" in s]
    has_intensity = len(intensity_samples) > 0
    if has_intensity and len(intensity_samples) != B:
        raise ValueError(
            "intensity_t is present on some but not all samples in the batch -- a mixed sidecar directory would silently pad the missing ones with zeros"
        )
    intensity_dim = intensity_samples[0]["intensity_t"].shape[1] if has_intensity else 0
    intensity_t = torch.zeros(B, max_t, intensity_dim) if has_intensity else None
    intensity_t1 = torch.zeros(B, max_t1, intensity_dim) if has_intensity else None
    intensity_sum_samples = [s for s in batch if "intensity_raw_sum_t" in s]
    has_intensity_sum = len(intensity_sum_samples) > 0
    if has_intensity_sum and len(intensity_sum_samples) != B:
        raise ValueError(
            "intensity_raw_sum_t is present on some but not all samples in the batch -- a mixed sidecar directory would silently pad the missing ones with zeros"
        )
    intensity_raw_sum_t = torch.zeros(B, max_t) if has_intensity_sum else None
    intensity_raw_sum_t1 = torch.zeros(B, max_t1) if has_intensity_sum else None
    occ_samples = [s for s in batch if "occ_next" in s]
    has_occ = len(occ_samples) > 0
    if has_occ and len(occ_samples) != B:
        raise ValueError(
            "occ_next is present on some but not all samples in the batch -- a mixed occupancy sidecar directory would silently pad the missing ones with zeros"
        )
    occ_next = torch.zeros(B, max_t, max_t1) if has_occ else None
    has_next = torch.zeros(B, max_t, max_t1) if has_occ else None
    occ_prev = torch.zeros(B, max_t, max_t1) if has_occ else None
    has_prev = torch.zeros(B, max_t, max_t1) if has_occ else None
    peak_next = torch.zeros(B, max_t, 3) if has_occ else None
    occ_fork_samples = [s for s in batch if "occ_fork_next" in s]
    has_occ_fork = len(occ_fork_samples) > 0
    if has_occ_fork and len(occ_fork_samples) != B:
        raise ValueError(
            "occ_fork_next is present on some but not all samples in the batch -- a mixed occupancy-division sidecar directory would silently pad the missing ones with zeros"
        )
    occ_fork_next = torch.zeros(B, max_t, max_t1) if has_occ_fork else None
    occ_fork_has_next = torch.zeros(B, max_t, max_t1) if has_occ_fork else None
    occ_fork_prev = torch.zeros(B, max_t, max_t1) if has_occ_fork else None
    occ_fork_has_prev = torch.zeros(B, max_t, max_t1) if has_occ_fork else None
    next_maps = None
    map_samples = [s for s in batch if "next_maps" in s]
    if map_samples:
        if len(map_samples) != B:
            raise ValueError(
                "next_maps is present on some but not all samples in the batch -- rebuild the occupancy sidecar with src/build_caches.py soon (next_maps_fp16)"
            )
        (z, y, x) = map_samples[0]["next_maps"].shape[1:]
        next_maps = torch.zeros(B, max_t, z, y, x)
    temporal_samples = [s for s in batch if "soon_tm1" in s]
    has_temporal = len(temporal_samples) > 0
    if has_temporal and len(temporal_samples) != B:
        raise ValueError(
            "soon_tm1 is present on some but not all samples in the batch -- a mixed soon_temporal flag would silently pad the missing ones with zeros"
        )
    soon_tm2 = torch.zeros(B, max_t, soon_dim) if has_temporal else None
    soon_tm1 = torch.zeros(B, max_t, soon_dim) if has_temporal else None
    soon_tp2 = torch.zeros(B, max_t1, soon_dim) if has_temporal else None
    soon_has_tm2 = torch.zeros(B, max_t) if has_temporal else None
    soon_has_tm1 = torch.zeros(B, max_t) if has_temporal else None
    soon_has_tp2 = torch.zeros(B, max_t1) if has_temporal else None
    hidden_samples = [s for s in batch if "soon_hidden_t" in s]
    has_hidden = len(hidden_samples) > 0
    if has_hidden and len(hidden_samples) != B:
        raise ValueError(
            "soon_hidden_t is present on some but not all samples in the batch -- a partly-built hidden sidecar would silently pad the missing ones with zeros"
        )
    hidden_dim = hidden_samples[0]["soon_hidden_t"].shape[1] if has_hidden else 0
    soon_hidden_t = torch.zeros(B, max_t, hidden_dim) if has_hidden else None
    soon_hidden_t1 = torch.zeros(B, max_t1, hidden_dim) if has_hidden else None
    sister_samples = [s for s in batch if "sister_key" in s]
    if sister_samples and len(sister_samples) != B:
        raise ValueError(
            "sister_key is present on some but not all samples in the batch -- a mixed sidecar directory would silently score half the batch sister-blind"
        )
    max_sister = max((len(s["sister_key"]) for s in sister_samples), default=0)
    sister_key = torch.full((B, max_sister), int(SISTER_PAD_KEY), dtype=torch.long) if sister_samples else None
    sister_logit = torch.zeros(B, max_sister) if sister_samples else None
    mask_t = torch.zeros(B, max_t, dtype=torch.bool)
    mask_t1 = torch.zeros(B, max_t1, dtype=torch.bool)
    ctx_samples = [s for s in batch if "ctx_feat_tm1" in s]
    has_ctx = len(ctx_samples) > 0
    if has_ctx and len(ctx_samples) != B:
        raise ValueError(
            "ctx_feat_tm1 is present on some but not all samples in the batch -- a mixed edge_context_pool flag would silently pad the missing ones with zeros"
        )
    max_tm1 = max((s["ctx_feat_tm1"].shape[0] for s in ctx_samples), default=0) if has_ctx else 0
    max_t2 = max((s["ctx_feat_t2"].shape[0] for s in ctx_samples), default=0) if has_ctx else 0
    ctx_feat_tm1 = torch.zeros(B, max_tm1, feat_dim) if has_ctx else None
    ctx_feat_t2 = torch.zeros(B, max_t2, feat_dim) if has_ctx else None
    ctx_coords_tm1 = torch.zeros(B, max_tm1, 3) if has_ctx else None
    ctx_coords_t2 = torch.zeros(B, max_t2, 3) if has_ctx else None
    ctx_volumes_tm1 = torch.zeros(B, max_tm1) if has_ctx else None
    ctx_volumes_t2 = torch.zeros(B, max_t2) if has_ctx else None
    ctx_mask_tm1 = torch.zeros(B, max_tm1, dtype=torch.bool) if has_ctx else None
    ctx_mask_t2 = torch.zeros(B, max_t2, dtype=torch.bool) if has_ctx else None
    ctx_vel_tm1 = torch.zeros(B, max_tm1, 4) if has_ctx else None
    ctx_vel_t1 = torch.zeros(B, max_t1, 4) if has_ctx else None
    ctx_flow_tm1 = torch.zeros(B, max_tm1, 3) if has_ctx else None
    ctx_flow_t1 = torch.zeros(B, max_t1, 3) if has_ctx else None
    ctx_prev_mask = torch.zeros(B, max_tm1, max_t, dtype=torch.bool) if has_ctx else None
    ctx_next_mask = torch.zeros(B, max_t1, max_t2, dtype=torch.bool) if has_ctx else None
    ctx_has_prev = torch.zeros(B) if has_ctx else None
    ctx_has_next = torch.zeros(B) if has_ctx else None
    ctx_soon_tm1 = torch.zeros(B, max_tm1, soon_dim) if has_ctx and has_soon else None
    ctx_soon_t2 = torch.zeros(B, max_t2, soon_dim) if has_ctx and has_soon else None
    ctx_intensity_tm1 = torch.zeros(B, max_tm1, intensity_dim) if has_ctx and has_intensity else None
    ctx_intensity_t2 = torch.zeros(B, max_t2, intensity_dim) if has_ctx and has_intensity else None
    ctx_soon_hidden_tm1 = torch.zeros(B, max_tm1, hidden_dim) if has_ctx and has_hidden else None
    ctx_soon_hidden_t2 = torch.zeros(B, max_t2, hidden_dim) if has_ctx and has_hidden else None
    ctx_prev_occ_next = torch.zeros(B, max_tm1, max_t) if has_ctx else None
    ctx_prev_has_occ_next = torch.zeros(B, max_tm1, max_t) if has_ctx else None
    ctx_prev_occ_prev = torch.zeros(B, max_tm1, max_t) if has_ctx else None
    ctx_prev_has_occ_prev = torch.zeros(B, max_tm1, max_t) if has_ctx else None
    ctx_prev_peak_next = torch.zeros(B, max_tm1, 3) if has_ctx else None
    ctx_next_occ_next = torch.zeros(B, max_t1, max_t2) if has_ctx else None
    ctx_next_has_occ_next = torch.zeros(B, max_t1, max_t2) if has_ctx else None
    ctx_next_occ_prev = torch.zeros(B, max_t1, max_t2) if has_ctx else None
    ctx_next_has_occ_prev = torch.zeros(B, max_t1, max_t2) if has_ctx else None
    ctx_next_peak_next = torch.zeros(B, max_t1, 3) if has_ctx else None
    for b, sample in enumerate(batch):
        nt = sample["feat_t"].shape[0]
        nt1 = sample["feat_t1"].shape[0]
        feat_t[b, :nt] = sample["feat_t"]
        feat_t1[b, :nt1] = sample["feat_t1"]
        coords_t[b, :nt] = sample["coords_t"]
        coords_t1[b, :nt1] = sample["coords_t1"]
        volumes_t[b, :nt] = sample["volumes_t"]
        volumes_t1[b, :nt1] = sample["volumes_t1"]
        if "vel_t" in sample:
            vel_t[b, :nt] = sample["vel_t"]
        if "flow_t" in sample:
            flow_t[b, :nt] = sample["flow_t"]
        target[b, :nt, :nt1] = sample["target"]
        if "birth_target" in sample:
            birth_target[b, :nt1] = sample["birth_target"]
        if "matched_t" in sample:
            matched_t[b, :nt] = sample["matched_t"]
        if "matched_t1" in sample:
            matched_t1[b, :nt1] = sample["matched_t1"]
        if has_fork and "parent_kind" in sample:
            parent_kind[b, :nt] = sample["parent_kind"]
            parent_child1[b, :nt] = sample["parent_child1"]
            parent_child2[b, :nt] = sample["parent_child2"]
            parent_mask[b, :nt] = sample["parent_mask"]
            if "parent_kind_weight" in sample:
                parent_kind_weight[b, :nt] = sample["parent_kind_weight"]
            child_parent[b, :nt1] = sample["child_parent"]
            child_null[b, :nt1] = sample["child_null"]
            child_mask[b, :nt1] = sample["child_mask"]
            forbidden_child[b, :nt, :nt1] = sample["forbidden_child"]
        if support_mask is not None and "support_mask" in sample:
            support_mask[b, :nt, :nt1] = sample["support_mask"]
        if soon_t is not None and "soon_t" in sample:
            soon_t[b, :nt] = sample["soon_t"]
            soon_t1[b, :nt1] = sample["soon_t1"]
        if intensity_t is not None and "intensity_t" in sample:
            intensity_t[b, :nt] = sample["intensity_t"]
            intensity_t1[b, :nt1] = sample["intensity_t1"]
        if intensity_raw_sum_t is not None and "intensity_raw_sum_t" in sample:
            intensity_raw_sum_t[b, :nt] = sample["intensity_raw_sum_t"]
            intensity_raw_sum_t1[b, :nt1] = sample["intensity_raw_sum_t1"]
        if occ_next is not None and "occ_next" in sample:
            occ_next[b, :nt, :nt1] = sample["occ_next"]
            has_next[b, :nt, :nt1] = sample["has_next"]
            occ_prev[b, :nt, :nt1] = sample["occ_prev"]
            has_prev[b, :nt, :nt1] = sample["has_prev"]
            peak_next[b, :nt] = sample["peak_next"]
            if next_maps is not None and "next_maps" in sample:
                next_maps[b, :nt] = sample["next_maps"]
        if occ_fork_next is not None and "occ_fork_next" in sample:
            occ_fork_next[b, :nt, :nt1] = sample["occ_fork_next"]
            occ_fork_has_next[b, :nt, :nt1] = sample["occ_fork_has_next"]
            occ_fork_prev[b, :nt, :nt1] = sample["occ_fork_prev"]
            occ_fork_has_prev[b, :nt, :nt1] = sample["occ_fork_has_prev"]
        if soon_tm1 is not None and "soon_tm1" in sample:
            soon_tm2[b, :nt] = sample["soon_tm2"]
            soon_tm1[b, :nt] = sample["soon_tm1"]
            soon_tp2[b, :nt1] = sample["soon_tp2"]
            soon_has_tm2[b, :nt] = sample["soon_has_tm2"]
            soon_has_tm1[b, :nt] = sample["soon_has_tm1"]
            soon_has_tp2[b, :nt1] = sample["soon_has_tp2"]
        if soon_hidden_t is not None and "soon_hidden_t" in sample:
            soon_hidden_t[b, :nt] = sample["soon_hidden_t"]
            soon_hidden_t1[b, :nt1] = sample["soon_hidden_t1"]
        if sister_key is not None:
            ns = len(sample["sister_key"])
            sister_key[b, :ns] = sample["sister_key"]
            sister_logit[b, :ns] = sample["sister_logit"]
        mask_t[b, :nt] = True
        mask_t1[b, :nt1] = True
        if ctx_feat_tm1 is not None:
            ntm1 = sample["ctx_feat_tm1"].shape[0]
            nt2 = sample["ctx_feat_t2"].shape[0]
            ctx_feat_tm1[b, :ntm1] = sample["ctx_feat_tm1"]
            ctx_feat_t2[b, :nt2] = sample["ctx_feat_t2"]
            ctx_coords_tm1[b, :ntm1] = sample["ctx_coords_tm1"]
            ctx_coords_t2[b, :nt2] = sample["ctx_coords_t2"]
            ctx_volumes_tm1[b, :ntm1] = sample["ctx_volumes_tm1"]
            ctx_volumes_t2[b, :nt2] = sample["ctx_volumes_t2"]
            ctx_mask_tm1[b, :ntm1] = sample["ctx_mask_tm1"]
            ctx_mask_t2[b, :nt2] = sample["ctx_mask_t2"]
            ctx_vel_tm1[b, :ntm1] = sample["ctx_vel_tm1"]
            ctx_vel_t1[b, :nt1] = sample["ctx_vel_t1"]
            ctx_flow_tm1[b, :ntm1] = sample["ctx_flow_tm1"]
            ctx_flow_t1[b, :nt1] = sample["ctx_flow_t1"]
            ctx_prev_mask[b, :ntm1, :nt] = sample["ctx_prev_mask"]
            ctx_next_mask[b, :nt1, :nt2] = sample["ctx_next_mask"]
            ctx_has_prev[b] = sample["ctx_has_prev"]
            ctx_has_next[b] = sample["ctx_has_next"]
            if ctx_soon_tm1 is not None and "ctx_soon_tm1" in sample:
                ctx_soon_tm1[b, :ntm1] = sample["ctx_soon_tm1"]
            if ctx_soon_t2 is not None and "ctx_soon_t2" in sample:
                ctx_soon_t2[b, :nt2] = sample["ctx_soon_t2"]
            if ctx_intensity_tm1 is not None and "ctx_intensity_tm1" in sample:
                ctx_intensity_tm1[b, :ntm1] = sample["ctx_intensity_tm1"]
            if ctx_intensity_t2 is not None and "ctx_intensity_t2" in sample:
                ctx_intensity_t2[b, :nt2] = sample["ctx_intensity_t2"]
            if ctx_soon_hidden_tm1 is not None and "ctx_soon_hidden_tm1" in sample:
                ctx_soon_hidden_tm1[b, :ntm1] = sample["ctx_soon_hidden_tm1"]
            if ctx_soon_hidden_t2 is not None and "ctx_soon_hidden_t2" in sample:
                ctx_soon_hidden_t2[b, :nt2] = sample["ctx_soon_hidden_t2"]
            ctx_prev_occ_next[b, :ntm1, :nt] = sample["ctx_prev_occ_next"]
            ctx_prev_has_occ_next[b, :ntm1, :nt] = sample["ctx_prev_has_occ_next"]
            ctx_prev_occ_prev[b, :ntm1, :nt] = sample["ctx_prev_occ_prev"]
            ctx_prev_has_occ_prev[b, :ntm1, :nt] = sample["ctx_prev_has_occ_prev"]
            ctx_prev_peak_next[b, :ntm1] = sample["ctx_prev_peak_next"]
            ctx_next_occ_next[b, :nt1, :nt2] = sample["ctx_next_occ_next"]
            ctx_next_has_occ_next[b, :nt1, :nt2] = sample["ctx_next_has_occ_next"]
            ctx_next_occ_prev[b, :nt1, :nt2] = sample["ctx_next_occ_prev"]
            ctx_next_has_occ_prev[b, :nt1, :nt2] = sample["ctx_next_has_occ_prev"]
            ctx_next_peak_next[b, :nt1] = sample["ctx_next_peak_next"]
    out = {
        "feat_t": feat_t,
        "feat_t1": feat_t1,
        "coords_t": coords_t,
        "coords_t1": coords_t1,
        "volumes_t": volumes_t,
        "volumes_t1": volumes_t1,
        "vel_t": vel_t,
        "flow_t": flow_t,
        "target": target,
        "birth_target": birth_target,
        "matched_t": matched_t,
        "matched_t1": matched_t1,
        "mask_t": mask_t,
        "mask_t1": mask_t1,
        "movie": [b["movie"] for b in batch],
        "t": [b["t"] for b in batch],
        "gap": [b.get("gap", 1) for b in batch],
    }
    if support_mask is not None:
        out["support_mask"] = support_mask
    if soon_t is not None:
        out["soon_t"] = soon_t
        out["soon_t1"] = soon_t1
    if intensity_t is not None:
        out["intensity_t"] = intensity_t
        out["intensity_t1"] = intensity_t1
    if intensity_raw_sum_t is not None:
        out["intensity_raw_sum_t"] = intensity_raw_sum_t
        out["intensity_raw_sum_t1"] = intensity_raw_sum_t1
    if occ_next is not None:
        out["occ_next"] = occ_next
        out["has_next"] = has_next
        out["occ_prev"] = occ_prev
        out["has_prev"] = has_prev
        out["peak_next"] = peak_next
        if next_maps is not None:
            out["next_maps"] = next_maps
    if occ_fork_next is not None:
        out["occ_fork_next"] = occ_fork_next
        out["occ_fork_has_next"] = occ_fork_has_next
        out["occ_fork_prev"] = occ_fork_prev
        out["occ_fork_has_prev"] = occ_fork_has_prev
    if soon_tm1 is not None:
        out["soon_tm2"] = soon_tm2
        out["soon_tm1"] = soon_tm1
        out["soon_tp2"] = soon_tp2
        out["soon_has_tm2"] = soon_has_tm2
        out["soon_has_tm1"] = soon_has_tm1
        out["soon_has_tp2"] = soon_has_tp2
    if soon_hidden_t is not None:
        out["soon_hidden_t"] = soon_hidden_t
        out["soon_hidden_t1"] = soon_hidden_t1
    if has_fork:
        out["parent_kind"] = parent_kind
        out["parent_child1"] = parent_child1
        out["parent_child2"] = parent_child2
        out["parent_mask"] = parent_mask
        out["parent_kind_weight"] = parent_kind_weight
        out["child_parent"] = child_parent
        out["child_null"] = child_null
        out["child_mask"] = child_mask
        out["forbidden_child"] = forbidden_child
    if sister_key is not None:
        out["sister_key"] = sister_key
        out["sister_logit"] = sister_logit
    if ctx_feat_tm1 is not None:
        out.update(
            {
                "ctx_feat_tm1": ctx_feat_tm1,
                "ctx_feat_t2": ctx_feat_t2,
                "ctx_coords_tm1": ctx_coords_tm1,
                "ctx_coords_t2": ctx_coords_t2,
                "ctx_volumes_tm1": ctx_volumes_tm1,
                "ctx_volumes_t2": ctx_volumes_t2,
                "ctx_mask_tm1": ctx_mask_tm1,
                "ctx_mask_t2": ctx_mask_t2,
                "ctx_vel_tm1": ctx_vel_tm1,
                "ctx_vel_t1": ctx_vel_t1,
                "ctx_flow_tm1": ctx_flow_tm1,
                "ctx_flow_t1": ctx_flow_t1,
                "ctx_prev_mask": ctx_prev_mask,
                "ctx_next_mask": ctx_next_mask,
                "ctx_has_prev": ctx_has_prev,
                "ctx_has_next": ctx_has_next,
                "ctx_prev_occ_next": ctx_prev_occ_next,
                "ctx_prev_has_occ_next": ctx_prev_has_occ_next,
                "ctx_prev_occ_prev": ctx_prev_occ_prev,
                "ctx_prev_has_occ_prev": ctx_prev_has_occ_prev,
                "ctx_prev_peak_next": ctx_prev_peak_next,
                "ctx_next_occ_next": ctx_next_occ_next,
                "ctx_next_has_occ_next": ctx_next_has_occ_next,
                "ctx_next_occ_prev": ctx_next_occ_prev,
                "ctx_next_has_occ_prev": ctx_next_has_occ_prev,
                "ctx_next_peak_next": ctx_next_peak_next,
            }
        )
        if ctx_soon_tm1 is not None:
            out["ctx_soon_tm1"] = ctx_soon_tm1
            out["ctx_soon_t2"] = ctx_soon_t2
        if ctx_intensity_tm1 is not None:
            out["ctx_intensity_tm1"] = ctx_intensity_tm1
            out["ctx_intensity_t2"] = ctx_intensity_t2
        if ctx_soon_hidden_tm1 is not None:
            out["ctx_soon_hidden_tm1"] = ctx_soon_hidden_tm1
            out["ctx_soon_hidden_t2"] = ctx_soon_hidden_t2
    return out
