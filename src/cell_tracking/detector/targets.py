import numba
import numpy as np
from cell_tracking.common import config
from cell_tracking.common.config import TRACK_SCALE
from cell_tracking.common.io import pooled_voxel_um


def split_bg(labels):
    """(instance labels with the BG sentinel removed, manual-background bool mask). Instance"""
    labels = np.asarray(labels)
    mbg = labels == config.BG_LABEL
    inst = labels.copy()
    inst[mbg] = 0
    return (inst, mbg)


def _masked_diffuse(mask, center, niter, spacing=None):
    """Iterative heat diffusion of a unit source at `center` over the 6-connected voxel grid"""
    ci, cj, ck = (int(c) for c in center)
    w = np.ones(3) if spacing is None else 1.0 / np.asarray(spacing, np.float64) ** 2
    return _diffuse_kernel(
        np.ascontiguousarray(mask, dtype=np.bool_),
        ci,
        cj,
        ck,
        int(niter),
        float(w[0]),
        float(w[1]),
        float(w[2]),
        float(2.0 * w.sum()),
    )


@numba.njit(cache=True)
def _diffuse_kernel(mask, ci, cj, ck, niter, w0, w1, w2, denom):
    Z, Y, X = mask.shape
    a = np.zeros((Z + 2, Y + 2, X + 2))
    b = np.zeros((Z + 2, Y + 2, X + 2))
    for _ in range(niter):
        a[ci + 1, cj + 1, ck + 1] = 1.0
        for z in range(Z):
            for y in range(Y):
                for x in range(X):
                    if mask[z, y, x]:
                        nb = (
                            w0 * (a[z, y + 1, x + 1] + a[z + 2, y + 1, x + 1])
                            + w1 * (a[z + 1, y, x + 1] + a[z + 1, y + 2, x + 1])
                            + w2 * (a[z + 1, y + 1, x] + a[z + 1, y + 1, x + 2])
                        )
                        b[z + 1, y + 1, x + 1] = nb / denom
                    else:
                        b[z + 1, y + 1, x + 1] = 0.0
        a, b = (b, a)
    a[ci + 1, cj + 1, ck + 1] = 1.0
    return a[1:-1, 1:-1, 1:-1].copy()


def masks_to_flows_3d(labels, spacing=None, niter_cap=200, aniso_diffusion=False):
    """Instance labels (Z,Y,X int) -> (flow[3,Z,Y,X] float32 unit vectors pointing to each"""
    from scipy import ndimage as ndi

    spacing = np.asarray(pooled_voxel_um() if spacing is None else spacing, np.float64)
    labels = np.asarray(labels)
    Z, Y, X = labels.shape
    flow = np.zeros((3, Z, Y, X), np.float32)
    fg = (labels > 0).astype(np.float32)
    if labels.max() == 0:
        return (flow, fg)
    objs = ndi.find_objects(labels)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sl = tuple((slice(max(0, s.start - 1), min(dim, s.stop + 1)) for s, dim in zip(sl, (Z, Y, X))))
        sub = labels[sl] == i
        if not sub.any():
            continue
        coords = np.argwhere(sub)
        mean = coords.mean(0)
        center = tuple(coords[((coords - mean) ** 2).sum(1).argmin()])
        extent = sum(s.stop - s.start for s in sl)
        niter = int(min(niter_cap, max(16, 2 * extent)))
        heat = _masked_diffuse(sub, center, niter, spacing if aniso_diffusion else None)
        T = np.log(1.0 + heat)
        g = np.gradient(T, spacing[0], spacing[1], spacing[2])
        norm = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) + 1e-12
        for a in range(3):
            comp = (g[a] / norm).astype(np.float32)
            comp[~sub] = 0.0
            flow[a][sl][sub] = comp[sub]
    return (flow, fg)


def slice_fg_threshold(sl, classes=None, scale=None):
    """Per-Z-slice intensity cut that separates tissue from medium for confident_background."""
    sl = np.asarray(sl)
    classes = int(config.OTSU_CLASSES if classes is None else classes)
    scale = float(config.OTSU_SCALE if scale is None else scale)
    if sl.size == 0 or not np.isfinite(sl).any() or sl.max() <= sl.min():
        return np.inf
    try:
        from skimage.filters import threshold_otsu, threshold_multiotsu
    except Exception:
        return float(np.quantile(sl, 0.5)) * scale

    def _otsu_or_median():
        try:
            return float(threshold_otsu(sl)) * scale
        except ValueError:
            return float(np.quantile(sl, 0.5)) * scale

    if classes <= 2:
        return _otsu_or_median()
    try:
        return float(threshold_multiotsu(sl, classes=classes)[0]) * scale
    except ValueError:
        return _otsu_or_median()


def confident_background(vol, dilate=None, otsu_classes=None):
    """Reliable-negative mask from INTENSITY (geometric, per-image adaptive; Order 26, ported"""
    from scipy import ndimage as ndi

    v = np.asarray(vol)
    thr = np.array([slice_fg_threshold(sl, classes=otsu_classes) for sl in v])
    cells = v > thr[:, None, None]
    dilate = int(config.BG_DILATE if dilate is None else dilate)
    tissue = ndi.binary_dilation(cells, iterations=dilate) if dilate > 0 else cells
    tissue = ndi.binary_fill_holes(tissue)
    medium = ~tissue
    lbl, n = ndi.label(medium)
    if n == 0:
        return np.zeros(v.shape, bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    keep = sizes >= config.BG_MIN_VOX
    if config.BG_BORDER_ONLY:
        edge = np.concatenate(
            [
                lbl[0].ravel(),
                lbl[-1].ravel(),
                lbl[:, 0].ravel(),
                lbl[:, -1].ravel(),
                lbl[:, :, 0].ravel(),
                lbl[:, :, -1].ravel(),
            ]
        )
        touch = np.zeros(sizes.shape, bool)
        touch[np.unique(edge)] = True
        touch[0] = False
        keep &= touch
    return keep[lbl]


def foreground_valid_mask(labels, img=None, manual_bg=None, bg=None):
    """Voxels where the prob head is supervised: inside an ANNOTATED instance (positive) OR in"""
    fg = np.asarray(labels) > 0
    bg = confident_background(img) if bg is None else np.asarray(bg)
    bg = bg & ~fg
    if manual_bg is not None:
        bg = bg | np.asarray(manual_bg) & ~fg
    return fg | bg


def _centroid_map_um(labels, spacing):
    """{track_id: (3,) physical-um centroid} for every nonzero label."""
    from scipy import ndimage as ndi

    ids = np.unique(labels)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return {}
    cs = ndi.center_of_mass(np.ones_like(labels, dtype=np.float32), labels, ids)
    return {int(i): np.asarray(c, np.float64) * spacing for i, c in zip(ids, np.atleast_2d(cs))}


def track_flow(labels_t, labels_future, spacing=None, div_children=None):
    """Per-voxel displacement to its OWN track id's centroid at t+k, for k = 1..K."""
    spacing = np.asarray(pooled_voxel_um() if spacing is None else spacing, np.float64)
    labels_t = np.asarray(labels_t)
    Z, Y, X = labels_t.shape
    K = len(labels_future)
    track = np.zeros((3 * K, Z, Y, X), np.float32)
    valid = np.zeros((K, Z, Y, X), bool)
    if K == 0:
        return (track, valid)
    ids = np.unique(labels_t)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return (track, valid)
    pos_um = np.stack(np.mgrid[0:Z, 0:Y, 0:X]).astype(np.float64) * spacing[:, None, None, None]
    div_children = div_children or {}
    for k, fut in enumerate(labels_future):
        if fut is None:
            continue
        cents = _centroid_map_um(np.asarray(fut), spacing)
        for i in ids:
            i = int(i)
            m = labels_t == i
            dests = []
            if k == 0 and i in div_children:
                dests = [cents[c] for c in div_children[i] if c in cents]
            if not dests and i in cents:
                dests = [cents[i]]
            if not dests:
                continue
            p = pos_um[:, m]
            if len(dests) == 1:
                dest = np.repeat(dests[0][:, None], p.shape[1], axis=1)
            else:
                d = np.stack([np.linalg.norm(p - t[:, None], axis=0) for t in dests])
                dest = np.stack(dests, 1)[:, d.argmin(0)]
            track[3 * k : 3 * k + 3][:, m] = ((dest - p) / TRACK_SCALE).astype(np.float32)
            valid[k][m] = True
    return (track, valid)


def time_to_division(labels_t, t, div_frames, track_frames, window=4):
    """Right-censored frames-until-this-cell-divides, per voxel."""
    from scipy import ndimage as ndi

    labels_t = np.asarray(labels_t)
    W = int(window)
    ttd = np.zeros(labels_t.shape, np.float32)
    observed = np.zeros(labels_t.shape, bool)
    censored = np.zeros(labels_t.shape, bool)
    for i, sl in enumerate(ndi.find_objects(labels_t), start=1):
        if sl is None:
            continue
        sub = labels_t[sl] == i
        future = [int(d) for d in div_frames.get(i, ()) if int(d) >= t]
        if future and min(future) - t <= W:
            ttd[sl][sub] = float(min(future) - t)
            observed[sl][sub] = True
            continue
        frames = track_frames.get(i, set())
        if all(t + o in frames for o in range(W + 1)):
            ttd[sl][sub] = float(W)
            censored[sl][sub] = True
    return (ttd, observed, censored)
