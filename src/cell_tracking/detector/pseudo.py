import numpy as np
from cell_tracking.common.config import BG_LABEL, SCALE
from cell_tracking.detector.points import (
    MAX_TRACK_LABEL,
    SPHERE_RADIUS_UM,
    _assign_nearest,
    _instance_centroids,
    _mask_piece,
    _match_gt_inside_instances,
    _sphere_piece,
    build_track_map,
    read_points,
)


def instance_mean_prob(inst, prob_logit):
    """``{id: mean sigmoid(prob)}`` over voxels of each nonzero instance."""
    inst = np.asarray(inst)
    ids = np.unique(inst)
    ids = ids[ids > 0]
    if ids.size == 0:
        return {}
    p = 1.0 / (1.0 + np.exp(-np.asarray(prob_logit, np.float64)))
    flat = inst.ravel()
    n = int(inst.max()) + 1
    sums = np.bincount(flat, weights=p.ravel(), minlength=n)
    counts = np.bincount(flat, minlength=n)
    return {int(i): float(sums[i] / max(int(counts[i]), 1)) for i in ids.tolist()}


def gt_matched_instance_ids(decoded, gt_zyx):
    """Decode instance ids that contain a GT voxel (one-to-one, nearest-COM tiebreak)."""
    inst_ids, inst_zyx = _instance_centroids(decoded)
    gt_to_det = _match_gt_inside_instances(decoded, gt_zyx, inst_ids, inst_zyx)
    return {int(inst_ids[i]) for i in gt_to_det.tolist() if i >= 0}


def extra_candidates(decoded, conf, gt_zyx, min_prob):
    """Unmatched instances with ``conf >= min_prob``, sorted by id."""
    decoded = np.asarray(decoded)
    matched = gt_matched_instance_ids(decoded, gt_zyx)
    inst_ids, inst_zyx = _instance_centroids(decoded)
    keep_ids, keep_c = ([], [])
    for iid, c in zip(inst_ids.tolist(), inst_zyx):
        iid = int(iid)
        if iid in matched:
            continue
        if float(conf.get(iid, 0.0)) < float(min_prob):
            continue
        keep_ids.append(iid)
        keep_c.append(c)
    if not keep_ids:
        return (keep_ids, np.zeros((0, 3), dtype=np.float64))
    return (keep_ids, np.asarray(keep_c, dtype=np.float64))


def _union_find(node_ids, edges):
    parent = {int(n): int(n) for n in node_ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s, t in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        ra, rb = (find(int(s)), find(int(t)))
        if ra != rb:
            parent[ra] = rb
    comps = {}
    for n in node_ids:
        comps.setdefault(find(int(n)), []).append(int(n))
    return [members for members in comps.values()]


def persist_extra_tids(coords_per_t, min_track_len, id_offset):
    """Link extra centroids and assign stable component ids to survivors."""
    from cell_tracking.detector.pseudo_link import link_twopass

    n_t = len(coords_per_t)
    frames = [np.asarray(c, dtype=np.float64).reshape(-1, 3) for c in coords_per_t]
    g = link_twopass(frames)
    det_of = {}
    counts = {}
    for i, nid in enumerate(np.asarray(g.node_ids).tolist()):
        t = int(g.node_t[i])
        det_of[int(nid)] = (t, counts.get(t, 0))
        counts[t] = counts.get(t, 0) + 1
    out = [{} for _ in range(n_t)]
    if g.node_ids.size == 0:
        return out
    comps = [m for m in _union_find(g.node_ids.tolist(), g.edges) if len(m) >= int(min_track_len)]
    comps.sort(key=lambda m: min(m))
    offset = int(id_offset)
    for rank, members in enumerate(comps):
        tid = offset + rank + 1
        if tid >= MAX_TRACK_LABEL:
            raise ValueError(
                f"extra track id {tid} collides with MAX_TRACK_LABEL={MAX_TRACK_LABEL} (id_offset={offset}, n_components={len(comps)})"
            )
        for nid in members:
            t, di = det_of[int(nid)]
            out[t][di] = tid
    return out


def _instance_coords_map(decoded):
    """``{iid: (M,3) int64 voxel coords}`` for every nonzero instance, in ONE pass."""
    decoded = np.asarray(decoded)
    flat = decoded.reshape(-1)
    nz = np.flatnonzero(flat)
    if nz.size == 0:
        return {}
    vals = flat[nz]
    order = np.argsort(vals, kind="stable")
    nz, vals = (nz[order], vals[order])
    coords = np.stack(np.unravel_index(nz, decoded.shape), axis=1).astype(np.int64)
    uniq, starts = np.unique(vals, return_index=True)
    ends = np.append(starts[1:], vals.size)
    return {int(u): coords[s:e] for u, s, e in zip(uniq.tolist(), starts.tolist(), ends.tolist())}


_EMPTY_COORDS = np.zeros((0, 3), dtype=np.int64)


def overlay_persistent_extras(
    decoded,
    geff_path,
    t,
    *,
    extra_iids,
    extra_tids,
    painted=None,
    track_map=None,
    recenter=True,
    radius_um=SPHERE_RADIUS_UM,
):
    """Native ``uint16``: hand paintings kept, other GT recalled or stamped, extras filled in."""
    decoded = np.asarray(decoded)
    shape = tuple(int(s) for s in decoded.shape)
    tm = build_track_map(geff_path) if track_map is None else track_map
    ids, zyx = read_points(geff_path, t)
    keep = np.array([int(i) in tm for i in ids.tolist()], dtype=bool)
    ids, zyx = (ids[keep], zyx[keep])
    labels = np.array([tm[int(i)] for i in ids.tolist()], dtype=np.int64)
    present = set()
    if painted is not None:
        painted = np.asarray(painted)
        if painted.shape != shape:
            raise ValueError(f"painted {painted.shape} does not match decoded {shape}")
        present = set(np.unique(painted).tolist()) - {0, BG_LABEL}
    inst_ids, inst_zyx = _instance_centroids(decoded)
    gt_to_det = _match_gt_inside_instances(decoded, zyx, inst_ids, inst_zyx)
    coords_map = _instance_coords_map(decoded)
    gt_pieces = []
    n_recalled = n_stamped = n_recalled_fallback = n_painted = 0
    for lab, c, di in zip(labels.tolist(), zyx, gt_to_det.tolist()):
        if lab in present:
            n_painted += 1
            continue
        used_mask = False
        if di >= 0:
            iid = int(inst_ids[di])
            src = coords_map.get(iid, _EMPTY_COORDS)
            if src.size:
                if recenter:
                    src = src + np.round(np.asarray(c, np.float64) - inst_zyx[di]).astype(np.int64)
                piece = _mask_piece(src, shape, c, lab, SCALE)
                if piece[0].size:
                    gt_pieces.append(piece)
                    n_recalled += 1
                    used_mask = True
                else:
                    n_recalled_fallback += 1
        if not used_mask:
            gt_pieces.append(_sphere_piece(shape, c, lab, radius_um, SCALE))
            n_stamped += 1
    extra_pieces = []
    iid_to_c = {int(i): c for i, c in zip(inst_ids.tolist(), inst_zyx)} if inst_ids.size else {}
    n_extras = 0
    for iid, tid in zip(extra_iids, extra_tids):
        iid, tid = (int(iid), int(tid))
        src = coords_map.get(iid, _EMPTY_COORDS)
        if not src.size:
            continue
        center = iid_to_c.get(iid)
        if center is None:
            center = src.mean(axis=0)
        extra_pieces.append(_mask_piece(src, shape, center, tid, SCALE))
        n_extras += 1
    extras_canvas = _assign_nearest(shape, extra_pieces)
    gt_canvas = _assign_nearest(shape, gt_pieces)
    combined = np.where(gt_canvas > 0, gt_canvas, extras_canvas).astype(np.uint16)
    stats = {
        "n_gt": int(len(labels)),
        "recalled": n_recalled,
        "stamped": n_stamped,
        "recalled_fallback": n_recalled_fallback,
        "painted": n_painted,
        "n_extras": n_extras,
        "bg_conflicts": 0,
    }
    if painted is None:
        return (combined, stats)
    bg_conflicts = int(((painted == BG_LABEL) & (combined > 0)).sum())
    out = painted.astype(np.uint16, copy=True)
    free = painted == 0
    out[free] = combined[free]
    stats["bg_conflicts"] = bg_conflicts
    return (out, stats)


def build_movie_labels(
    frames, geff_path, *, min_prob=0.85, min_track_len=3, painted_frames=None, recenter=True, radius_um=SPHERE_RADIUS_UM
):
    """Full movie: extras persist-filtered, then overlay GT/painted per frame."""
    tm = build_track_map(geff_path)
    id_offset = max(tm.values(), default=0)
    n_t = len(frames)
    extra_ids_per_t = []
    coords_per_t = []
    n_det_raw = n_det_after_prob = 0
    for t, (decoded, conf) in enumerate(frames):
        ids, zyx = read_points(geff_path, t)
        keep = np.array([int(i) in tm for i in ids.tolist()], dtype=bool)
        zyx = zyx[keep]
        n_det_raw += int(len(_instance_centroids(decoded)[0]))
        eids, cents = extra_candidates(decoded, conf, zyx, min_prob)
        n_det_after_prob += len(eids)
        extra_ids_per_t.append(eids)
        coords_per_t.append(cents)
    tid_maps = persist_extra_tids(coords_per_t, min_track_len, id_offset)
    n_det_after_persist = sum(len(m) for m in tid_maps)
    extra_tids_used = set()
    for m in tid_maps:
        extra_tids_used.update(m.values())
    painted_frames = painted_frames if painted_frames is not None else [None] * n_t
    if len(painted_frames) != n_t:
        raise ValueError(f"painted_frames length {len(painted_frames)} != n_t {n_t}")
    out = []
    totals = {
        "n_gt": 0,
        "recalled": 0,
        "stamped": 0,
        "painted": 0,
        "n_extras": 0,
        "bg_conflicts": 0,
        "n_frames_written": 0,
    }
    for t, (decoded, conf) in enumerate(frames):
        survivors = tid_maps[t]
        extra_iids = [extra_ids_per_t[t][di] for di in sorted(survivors)]
        extra_tids = [survivors[di] for di in sorted(survivors)]
        lbl, st = overlay_persistent_extras(
            decoded,
            geff_path,
            t,
            extra_iids=extra_iids,
            extra_tids=extra_tids,
            painted=painted_frames[t],
            track_map=tm,
            recenter=recenter,
            radius_um=radius_um,
        )
        if int((lbl > 0).sum()) == 0:
            out.append(None)
            continue
        out.append(lbl)
        totals["n_frames_written"] += 1
        for k in ("n_gt", "recalled", "stamped", "painted", "n_extras", "bg_conflicts"):
            totals[k] += st[k]
    totals.update(
        {
            "n_det_raw": n_det_raw,
            "n_det_after_prob": n_det_after_prob,
            "n_det_after_persist": n_det_after_persist,
            "n_extras_kept": len(extra_tids_used),
        }
    )
    return (out, totals)
