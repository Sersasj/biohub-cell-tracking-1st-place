import collections
from pathlib import Path
import numpy as np
from cell_tracking.common.config import BG_LABEL, SCALE

SPHERE_RADIUS_UM = 4.305
MAX_TRACK_LABEL = BG_LABEL - 1


def read_points(geff_path, t):
    """`(node_ids uint64 [K], zyx float [K,3])` for the GT nodes at timepoint `t`."""
    if geff_path is None or not Path(geff_path).exists():
        return (np.empty(0, dtype=np.uint64), np.empty((0, 3), dtype=np.float64))
    import zarr

    g = zarr.open(str(geff_path), mode="r")
    tt = np.asarray(g["nodes/props/t/values"])
    sel = tt == int(t)
    ids = np.asarray(g["nodes/ids"])[sel]
    zyx = np.stack([np.asarray(g[f"nodes/props/{a}/values"])[sel].astype(np.float64) for a in ("z", "y", "x")], axis=1)
    return (ids, zyx)


def gt_frames(geff_path):
    """`{t: n_points}` over the whole movie -- which timepoints carry GT at all."""
    if geff_path is None or not Path(geff_path).exists():
        return {}
    import zarr

    g = zarr.open(str(geff_path), mode="r")
    vals, cnts = np.unique(np.asarray(g["nodes/props/t/values"]), return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


def build_track_map(geff_path):
    """`{gt_node_id: track_label}`, compact 1..K, stable across every frame of the movie."""
    if geff_path is None or not Path(geff_path).exists():
        return {}
    import zarr

    g = zarr.open(str(geff_path), mode="r")
    node_ids = [int(x) for x in np.asarray(g["nodes/ids"])]
    try:
        edges = np.asarray(g["edges/ids"]).reshape(-1, 2)
    except Exception:
        edges = np.zeros((0, 2), dtype=np.int64)
    children = collections.defaultdict(list)
    parent = {}
    for a, b in edges.tolist():
        a, b = (int(a), int(b))
        children[a].append(b)
        parent[b] = a

    def is_root(n):
        p = parent.get(n)
        return p is None or len(children.get(p, ())) >= 2

    track, nxt = ({}, 1)
    for n in node_ids:
        if n in track or not is_root(n):
            continue
        tid, nxt = (nxt, nxt + 1)
        cur = n
        while True:
            track[cur] = tid
            ch = children.get(cur, [])
            if len(ch) == 1 and ch[0] not in track:
                cur = ch[0]
            else:
                break
    for n in node_ids:
        track.setdefault(n, nxt)
        nxt = max(nxt, track[n] + 1)
    return track


def stamp_spheres(shape, centers, labels, radius_um=SPHERE_RADIUS_UM, scale=SCALE):
    """`uint16 (Z,Y,X)`: an ellipsoid of physical radius `radius_um` per center, id `labels`."""
    shape = tuple(int(s) for s in shape)
    out = np.zeros(shape, dtype=np.uint16)
    centers = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    labels = np.asarray(labels).ravel()
    if labels.size == 0:
        return out
    if centers.shape != (labels.size, 3):
        raise ValueError(f"centers {centers.shape} does not match {labels.size} labels")
    bad = labels[(labels < 1) | (labels > MAX_TRACK_LABEL)]
    if bad.size:
        raise ValueError(f"track labels must be 1..{MAX_TRACK_LABEL} to fit uint16 beside BG_LABEL; got e.g. {bad[0]}")
    r_vox = np.asarray(radius_um, dtype=np.float64) / np.asarray(scale, dtype=np.float64)
    half = np.ceil(r_vox).astype(int)
    flat, dist2, lab = ([], [], [])
    for (cz, cy, cx), l in zip(centers, labels.tolist()):
        lo = [max(0, int(np.floor(c)) - h) for c, h in zip((cz, cy, cx), half)]
        hi = [min(s, int(np.floor(c)) + h + 1) for c, h, s in zip((cz, cy, cx), half, shape)]
        if any((a >= b for a, b in zip(lo, hi))):
            continue
        zz, yy, xx = np.ogrid[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        d2 = ((zz - cz) / r_vox[0]) ** 2 + ((yy - cy) / r_vox[1]) ** 2 + ((xx - cx) / r_vox[2]) ** 2
        inside = np.nonzero(d2 <= 1.0)
        if inside[0].size == 0:
            continue
        idx = np.ravel_multi_index([inside[0] + lo[0], inside[1] + lo[1], inside[2] + lo[2]], shape)
        flat.append(idx)
        dist2.append(d2[inside])
        lab.append(np.full(idx.size, l, dtype=np.uint16))
    if not flat:
        return out
    flat = np.concatenate(flat)
    dist2 = np.concatenate(dist2)
    lab = np.concatenate(lab)
    order = np.lexsort((dist2, flat))
    flat, lab = (flat[order], lab[order])
    first = np.ones(flat.size, dtype=bool)
    first[1:] = flat[1:] != flat[:-1]
    out.reshape(-1)[flat[first]] = lab[first]
    return out


def point_labels(geff_path, t, shape, *, track_map=None, radius_um=SPHERE_RADIUS_UM):
    """A `seg_*.npy`-shaped label volume built from the GT points at frame `t`."""
    tm = build_track_map(geff_path) if track_map is None else track_map
    ids, zyx = read_points(geff_path, t)
    keep = np.array([int(i) in tm for i in ids.tolist()], dtype=bool)
    labels = np.array([tm[int(i)] for i in ids[keep].tolist()], dtype=np.int64)
    return stamp_spheres(shape, zyx[keep], labels, radius_um=radius_um)


def densify(painted, geff_path, t, *, track_map=None, radius_um=SPHERE_RADIUS_UM):
    """Add a sphere for every GT track at `t` that `painted` does not already carry."""
    painted = np.asarray(painted)
    tm = build_track_map(geff_path) if track_map is None else track_map
    ids, zyx = read_points(geff_path, t)
    present = set(np.unique(painted).tolist()) - {0, BG_LABEL}
    labels, centers = ([], [])
    for nid, c in zip(ids.tolist(), zyx):
        tid = tm.get(int(nid))
        if tid is None or tid in present:
            continue
        labels.append(tid)
        centers.append(c)
    spheres = stamp_spheres(painted.shape, centers, labels, radius_um=radius_um)
    free = painted == 0
    bg_conflicts = int(((painted == BG_LABEL) & (spheres > 0)).sum())
    out = painted.astype(np.uint16, copy=True)
    out[free] = spheres[free]
    return (
        out,
        {
            "painted": len(present),
            "added": int(len(labels)),
            "stamped": int(len(np.unique(out[free & (spheres > 0)]))),
            "bg_conflicts": bg_conflicts,
        },
    )


def _instance_centroids(labels):
    """``(ids, zyx (k,3))`` of every nonzero label, ids sorted."""
    from scipy import ndimage as ndi

    ids = np.unique(labels)
    ids = ids[(ids > 0) & (ids != BG_LABEL)]
    if ids.size == 0:
        return (ids, np.zeros((0, 3), dtype=np.float64))
    cs = ndi.center_of_mass(np.ones_like(labels, dtype=np.float32), labels, ids)
    return (ids, np.asarray(cs, dtype=np.float64))


def _match_gt_inside_instances(decoded, gt_zyx, inst_ids, inst_zyx, scale=SCALE):
    """One-to-one: a GT whose rounded voxel falls in an instance claims it."""
    decoded = np.asarray(decoded)
    gt = np.asarray(gt_zyx, dtype=np.float64).reshape(-1, 3)
    n_gt = int(gt.shape[0])
    gt_to_det = np.full(n_gt, -1, dtype=np.int64)
    if n_gt == 0 or inst_ids.size == 0:
        return gt_to_det
    shape = np.asarray(decoded.shape, dtype=np.int64)
    iid_to_di = {int(i): di for di, i in enumerate(np.asarray(inst_ids).tolist())}
    vs = np.asarray(scale, dtype=np.float64)
    by_inst = collections.defaultdict(list)
    for gi, c in enumerate(gt):
        zyx = np.round(c).astype(np.int64)
        if (zyx < 0).any() or (zyx >= shape).any():
            continue
        iid = int(decoded[tuple(zyx)])
        if iid <= 0 or iid == BG_LABEL or iid not in iid_to_di:
            continue
        by_inst[iid].append(gi)
    for iid, gis in by_inst.items():
        di = iid_to_di[int(iid)]
        if len(gis) == 1:
            gt_to_det[gis[0]] = di
            continue
        com = inst_zyx[di]
        d = [float(np.linalg.norm((gt[gi] - com) * vs)) for gi in gis]
        gt_to_det[gis[int(np.argmin(d))]] = di
    return gt_to_det


def _assign_nearest(shape, pieces):
    """Nearest-GT-centre raster of ``pieces``: each is ``(flat_idx, d2_um, labels)``."""
    out = np.zeros(tuple(int(s) for s in shape), dtype=np.uint16)
    pieces = [p for p in pieces if p[0].size]
    if not pieces:
        return out
    flat = np.concatenate([p[0] for p in pieces])
    dist2 = np.concatenate([p[1] for p in pieces])
    lab = np.concatenate([p[2] for p in pieces])
    order = np.lexsort((dist2, flat))
    flat, lab = (flat[order], lab[order])
    first = np.ones(flat.size, dtype=bool)
    first[1:] = flat[1:] != flat[:-1]
    out.reshape(-1)[flat[first]] = lab[first]
    return out


def _sphere_piece(shape, center, label, radius_um, scale):
    """Ellipsoid of physical radius `radius_um`; ranked by µm² to `center`."""
    r_vox = np.asarray(radius_um, dtype=np.float64) / np.asarray(scale, dtype=np.float64)
    sp = np.asarray(scale, dtype=np.float64)
    cz, cy, cx = (float(c) for c in center)
    half = np.ceil(r_vox).astype(int)
    lo = [max(0, int(np.floor(c)) - h) for c, h in zip((cz, cy, cx), half)]
    hi = [min(s, int(np.floor(c)) + h + 1) for c, h, s in zip((cz, cy, cx), half, shape)]
    if any((a >= b for a, b in zip(lo, hi))):
        return (np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.uint16))
    zz, yy, xx = np.ogrid[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    d2n = ((zz - cz) / r_vox[0]) ** 2 + ((yy - cy) / r_vox[1]) ** 2 + ((xx - cx) / r_vox[2]) ** 2
    inside = np.nonzero(d2n <= 1.0)
    if inside[0].size == 0:
        return (np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.uint16))
    z = inside[0] + lo[0]
    y = inside[1] + lo[1]
    x = inside[2] + lo[2]
    idx = np.ravel_multi_index((z, y, x), shape)
    d2 = ((z - cz) * sp[0]) ** 2 + ((y - cy) * sp[1]) ** 2 + ((x - cx) * sp[2]) ** 2
    return (idx, d2, np.full(idx.size, int(label), dtype=np.uint16))


def _mask_piece(zyx, shape, center, label, scale):
    """Paint the listed voxels; ranked by µm² to `center`. Clips to `shape`."""
    zyx = np.asarray(zyx, dtype=np.int64).reshape(-1, 3)
    if zyx.size == 0:
        return (np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.uint16))
    keep = np.all((zyx >= 0) & (zyx < np.asarray(shape, dtype=np.int64)), axis=1)
    zyx = zyx[keep]
    if zyx.size == 0:
        return (np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.uint16))
    sp = np.asarray(scale, dtype=np.float64)
    cz, cy, cx = (float(c) for c in center)
    idx = np.ravel_multi_index(zyx.T, shape)
    d2 = ((zyx[:, 0] - cz) * sp[0]) ** 2 + ((zyx[:, 1] - cy) * sp[1]) ** 2 + ((zyx[:, 2] - cx) * sp[2]) ** 2
    return (idx, d2, np.full(idx.size, int(label), dtype=np.uint16))
