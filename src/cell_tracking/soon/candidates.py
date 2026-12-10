from __future__ import annotations
from cell_tracking.soon.crops import crop_origin
import numpy as np
from cell_tracking.common.config import SCALE as NATIVE_SCALE_UM
from cell_tracking.soon.crops import CROP_SIZE

CAND_DIRS = ("prev", "next")
CAND_MIN_SEP_UM = 3.0
DET_MATCH_UM = 5.0


def nodes_by_time(gt):
    """``{t: (N, 3) zyx}`` of every GEFF node, the index the candidate lists need."""
    t = np.asarray(gt.node_t, dtype=np.int64)
    zyx = np.stack(
        [
            np.asarray(gt.node_z, dtype=np.float64),
            np.asarray(gt.node_y, dtype=np.float64),
            np.asarray(gt.node_x, dtype=np.float64),
        ],
        axis=1,
    )
    return {int(v): zyx[t == v] for v in np.unique(t)}


def frozen_frame_pairs(nodes_by_t, min_overlap=0.9, decimals=3):
    """``{t}`` where the nodes at ``t+1`` sit on the same coordinates as those at ``t``."""
    keys = {t: {tuple(p) for p in np.round(zyx, decimals).tolist()} for t, zyx in nodes_by_t.items()}
    out = set()
    for t, a in keys.items():
        b = keys.get(t + 1)
        if not a or not b:
            continue
        if len(a & b) >= float(min_overlap) * max(len(a), len(b)):
            out.add(int(t))
    return out


def detections_by_time(cache_dir, movie):
    """``{t: (N, 3) native zyx}`` of the cached detections, frame index = sorted position."""
    from cell_tracking.linker.cache import list_cached_frames, read_frame_cache

    out = {}
    for t, path in enumerate(list_cached_frames(cache_dir, movie)):
        out[t] = np.asarray(read_frame_cache(path)["coords_native"], dtype=np.float64).reshape(-1, 3)
    return out


def frozen_pairs_from_detections(det_by_t):
    """``{t}`` where the detections at ``t+1`` are bit-identical to those at ``t``."""
    out = set()
    for t, a in det_by_t.items():
        b = det_by_t.get(t + 1)
        if b is None or len(a) == 0:
            continue
        if a.shape == b.shape and bool(np.array_equal(a, b)):
            out.add(int(t))
    return out


def snap_to_detections(points, dets, match_um=DET_MATCH_UM, scale_um=NATIVE_SCALE_UM):
    """Index of the nearest detection within ``match_um`` for each point, -1 if none."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(dets, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or len(d) == 0:
        return np.full(len(pts), -1, dtype=np.int64)
    dist = np.linalg.norm((pts[:, None, :] - d[None, :, :]) * np.asarray(scale_um, np.float64), axis=2)
    idx = dist.argmin(axis=1)
    return np.where(dist[np.arange(len(idx)), idx] <= float(match_um), idx, -1)


def drop_own_detections(dets, positives, match_um=DET_MATCH_UM, scale_um=NATIVE_SCALE_UM):
    """``dets`` without the detection snapped to ANY positive (all positives, one crop)."""
    d = np.asarray(dets, dtype=np.float64).reshape(-1, 3)
    if len(d) == 0 or not positives:
        return d
    own = snap_to_detections(positives, d, match_um, scale_um)
    keep = np.ones(len(d), dtype=bool)
    keep[own[own >= 0]] = False
    return d[keep]


def add_detection_negatives(
    item, det_by_t, crop_size=CROP_SIZE, scale_um=NATIVE_SCALE_UM, dedupe_um=1.0, own_match_um=0.0, stats=None, stride=1
):
    """Extend a crop's candidate lists with the in-crop detections at t±1."""
    if not det_by_t:
        return item
    t = int(item["t"])
    query = item["zyx"]
    empty = np.zeros((0, 3), dtype=np.float64)
    scale = np.asarray(scale_um, dtype=np.float64)
    tag = "" if int(stride) == 1 else str(int(stride))
    for dt, pos_key, cand_key in (
        (-int(stride), f"prev{tag}_zyx", f"cand_prev{tag}_zyx"),
        (int(stride), f"next{tag}_zyx", f"cand_next{tag}_zyx"),
    ):
        if int(stride) > 1 and item.get(pos_key) is None:
            continue
        raw = det_by_t.get(t + dt, empty)
        positives = item.get(pos_key) or []
        dets = _candidates(raw, query, positives, crop_size, scale_um)
        if own_match_um > 0 and positives:
            n_before = len(dets)
            dets = _candidates(
                drop_own_detections(raw, positives, own_match_um, scale_um), query, positives, crop_size, scale_um
            )
            if stats is not None:
                entry = stats.setdefault((int(item.get("y", -1)), CAND_DIRS[int(dt > 0)] + tag), [0, 0])
                entry[0] += len(dets)
                entry[1] += n_before - len(dets)
        elif stats is not None:
            entry = stats.setdefault((int(item.get("y", -1)), CAND_DIRS[int(dt > 0)] + tag), [0, 0])
            entry[0] += len(dets)
        if not dets:
            continue
        have = list(item.get(cand_key) or [])
        for d in dets:
            if have:
                sep = np.linalg.norm((np.asarray(have, dtype=np.float64) - np.asarray(d)) * scale, axis=1)
                if float(sep.min()) < float(dedupe_um):
                    continue
            have.append(d)
        item[cand_key] = have
    if int(stride) == 1:
        item["contested"] = _is_contested(item.get("cand_next_zyx") or [], item.get("next_zyx") or [], query, scale_um)
    return item


def mask_frozen_candidates(item, frozen):
    """Empty the candidate list of a direction whose frame pair is frozen."""
    t = int(item["t"])
    if t in frozen:
        item["cand_next_zyx"] = []
        item["contested"] = False
    if t - 1 in frozen:
        item["cand_prev_zyx"] = []
    return item


POS_MATCH_MARGIN_UM = 1.5


def match_positive_sites(
    positives, dets, match_um=DET_MATCH_UM, margin_um=POS_MATCH_MARGIN_UM, scale_um=NATIVE_SCALE_UM
):
    """``(sites, matched)`` for GEFF ``positives``: each positive's detection when the match"""
    pos = [tuple(float(v) for v in p) for p in positives]
    d = np.asarray(dets, dtype=np.float64).reshape(-1, 3)
    if not pos or len(d) == 0:
        return (pos, [0] * len(pos))
    dist = np.linalg.norm((np.asarray(pos)[:, None, :] - d[None, :, :]) * np.asarray(scale_um, np.float64), axis=2)
    order = np.argsort(dist, axis=1)
    nearest = order[:, 0]
    sites, matched = ([], [])
    for i, j in enumerate(nearest):
        d1 = dist[i, j]
        d2 = dist[i, order[i, 1]] if d.shape[0] > 1 else np.inf
        unique = int((nearest == j).sum()) == 1
        ok = d1 <= float(match_um) and d2 - d1 >= float(margin_um) and unique
        sites.append(tuple(float(v) for v in d[j]) if ok else pos[i])
        matched.append(int(ok))
    return (sites, matched)


def add_positive_sites(
    item, det_by_t, frozen=(), match_um=DET_MATCH_UM, margin_um=POS_MATCH_MARGIN_UM, stats=None, stride=1
):
    """Set ``pos_site_{prev,next}_zyx`` / ``pos_site_{prev,next}_matched`` on a GEFF item."""
    t = int(item["t"])
    k = int(stride)
    tag = "" if k == 1 else str(k)
    for dt, direction in ((-k, "prev"), (k, "next")):
        positives = item.get(f"{direction}{tag}_zyx")
        if k > 1 and positives is None:
            continue
        positives = positives or []
        pairs = range(t, t + k) if dt > 0 else range(t - k, t)
        if any(p in frozen for p in pairs):
            sites, matched = ([], [])
        else:
            sites, matched = match_positive_sites(
                positives, det_by_t.get(t + dt, np.zeros((0, 3))), match_um, margin_um
            )
        direction = direction + tag
        item[f"pos_site_{direction}_zyx"] = sites
        item[f"pos_site_{direction}_matched"] = matched
        if stats is not None and sites:
            entry = stats.setdefault((int(item.get("y", -1)), direction), [0, 0])
            entry[0] += sum(matched)
            entry[1] += len(matched) - sum(matched)
    return item


def _in_crop(zyx, query_zyx, crop_size):
    """Rows of ``zyx`` inside the crop box around ``query_zyx``."""
    pts = np.asarray(zyx, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return pts
    rel = pts - np.asarray(crop_origin(query_zyx, crop_size), dtype=np.float64)
    size = np.asarray(crop_size, dtype=np.float64)
    return pts[((rel >= 0.0) & (rel < size)).all(axis=1)]


def _candidates(zyx, query_zyx, positives, crop_size, scale_um):
    """In-crop labelled nodes that are not one of ``positives``, as ``[(z, y, x), ...]``."""
    inside = _in_crop(zyx, query_zyx, crop_size)
    if len(inside) == 0:
        return []
    if positives:
        d = np.linalg.norm(
            (inside[:, None, :] - np.asarray(positives, dtype=np.float64)[None, :, :])
            * np.asarray(scale_um, dtype=np.float64),
            axis=2,
        )
        inside = inside[d.min(axis=1) > CAND_MIN_SEP_UM]
    return [tuple(float(v) for v in p) for p in inside]


def _is_contested(cands, positives, query_zyx, scale_um):
    """True when a competitor sits closer to the query than the nearest positive does."""
    if not cands or not positives:
        return False
    q = np.asarray(query_zyx, dtype=np.float64)
    s = np.asarray(scale_um, dtype=np.float64)
    d_cand = np.linalg.norm((np.asarray(cands, dtype=np.float64) - q) * s, axis=1)
    d_pos = np.linalg.norm((np.asarray(positives, dtype=np.float64) - q) * s, axis=1)
    return bool(d_cand.min() < d_pos.min())


def lineage_zyx(gt, parent, kids, r, nodes_by_t=None, crop_size=CROP_SIZE, scale_um=NATIVE_SCALE_UM):
    """Graph occupancy around node ``r``: predecessor at t-1, children at t+1, same-t siblings."""
    r = int(r)
    t = int(gt.node_t[r])

    def zyx_of(i):
        return (float(gt.node_z[i]), float(gt.node_y[i]), float(gt.node_x[i]))

    prev = []
    pr = parent.get(r)
    if pr is not None and int(gt.node_t[int(pr)]) == t - 1:
        prev.append(zyx_of(int(pr)))
    nxt = [zyx_of(int(k)) for k in kids.get(r, []) if int(gt.node_t[int(k)]) == t + 1]
    extra = []
    if pr is not None:
        extra = [zyx_of(int(k)) for k in kids.get(int(pr), []) if int(k) != r and int(gt.node_t[int(k)]) == t]
    out = {
        "prev_zyx": prev,
        "next_zyx": nxt,
        "t_extra_zyx": extra,
        "cand_prev_zyx": [],
        "cand_next_zyx": [],
        "contested": False,
    }
    if nodes_by_t is None:
        return out
    query = zyx_of(r)
    empty = np.zeros((0, 3), dtype=np.float64)
    out["cand_prev_zyx"] = _candidates(nodes_by_t.get(t - 1, empty), query, prev, crop_size, scale_um)
    out["cand_next_zyx"] = _candidates(nodes_by_t.get(t + 1, empty), query, nxt, crop_size, scale_um)
    out["contested"] = _is_contested(out["cand_next_zyx"], nxt, query, scale_um)
    return out


STRIDE_KEYS = (
    "prev_zyx",
    "next_zyx",
    "cand_prev_zyx",
    "cand_next_zyx",
    "pos_site_prev_zyx",
    "pos_site_next_zyx",
    "pos_site_prev_matched",
    "pos_site_next_matched",
)


def lineage_at_stride(gt, parent, kids, r, stride, nodes_by_t=None, crop_size=CROP_SIZE, scale_um=NATIVE_SCALE_UM):
    """Occupancy targets for node ``r`` when ``t±stride`` is the observed neighbour frame."""
    r = int(r)
    t_of = np.asarray(gt.node_t)

    def zyx_of(i):
        return (float(gt.node_z[i]), float(gt.node_y[i]), float(gt.node_x[i]))

    cur, prev = (r, None)
    for _ in range(int(stride)):
        p = parent.get(cur)
        if p is None or int(t_of[int(p)]) != int(t_of[cur]) - 1:
            cur = None
            break
        cur = int(p)
    if cur is not None:
        prev = [zyx_of(cur)]
    front = [r]
    for _ in range(int(stride)):
        nxt = []
        for f in front:
            ch = [int(k) for k in kids.get(f, []) if int(t_of[int(k)]) == int(t_of[f]) + 1]
            if not ch:
                nxt = None
                break
            nxt += ch
        if nxt is None:
            front = None
            break
        front = nxt
    nxt_zyx = [zyx_of(f) for f in front] if front is not None else None
    t = int(t_of[r])
    out = {"prev_zyx": prev, "next_zyx": nxt_zyx, "cand_prev_zyx": [], "cand_next_zyx": []}
    if nodes_by_t is not None:
        empty = np.zeros((0, 3), dtype=np.float64)
        query = zyx_of(r)
        if prev is not None:
            out["cand_prev_zyx"] = _candidates(nodes_by_t.get(t - stride, empty), query, prev, crop_size, scale_um)
        if nxt_zyx is not None:
            out["cand_next_zyx"] = _candidates(nodes_by_t.get(t + stride, empty), query, nxt_zyx, crop_size, scale_um)
    return out


def stride_view_multi(item, prev_k, next_k):
    """Like :func:`stride_view` but the two directions are independent offsets, e.g."""
    prev_k, next_k = (int(prev_k), int(next_k))
    if prev_k == 1 and next_k == 1:
        return item
    prev_tag = "" if prev_k == 1 else str(prev_k)
    next_tag = "" if next_k == 1 else str(next_k)
    if prev_tag and (not item.get(f"has_prev{prev_tag}")):
        return None
    if next_tag and (not item.get(f"has_next{next_tag}")):
        return None
    view = dict(item)
    for key in STRIDE_KEYS:
        if "prev" in key:
            base = key.replace("prev", "prev" + prev_tag, 1) if prev_tag else key
        else:
            base = key.replace("next", "next" + next_tag, 1) if next_tag else key
        val = item.get(base)
        view[key] = [] if val is None else val
    view["stride"] = (prev_k, next_k)
    return view
