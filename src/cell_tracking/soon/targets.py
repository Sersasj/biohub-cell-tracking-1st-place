from __future__ import annotations
from cell_tracking.soon.crops import as_zyx_list, crop_origin
import numpy as np
from cell_tracking.common.config import SCALE as NATIVE_SCALE_UM
from cell_tracking.soon.auxiliary import CLASS_AWARE_FRAMES

AUX_RADIUS_UM = 1.625


def _ellipsoid_dist2(shape, world_zyx_list, query_zyx, radius_um, scale_um, origin=None):
    """Per-point ``(Z, Y, X)`` squared-anisotropic-distance grids, generator form."""
    Z, Y, X = (int(s) for s in shape)
    if origin is None:
        origin = crop_origin(query_zyx, (Z, Y, X))
    scale = np.asarray(scale_um, dtype=np.float32).reshape(3)
    sigma = float(radius_um) / scale
    zz = np.arange(Z, dtype=np.float32)[:, None, None]
    yy = np.arange(Y, dtype=np.float32)[None, :, None]
    xx = np.arange(X, dtype=np.float32)[None, None, :]
    for w in world_zyx_list:
        lz = float(w[0]) - origin[0]
        ly = float(w[1]) - origin[1]
        lx = float(w[2]) - origin[2]
        yield (((zz - lz) / sigma[0]) ** 2 + ((yy - ly) / sigma[1]) ** 2 + ((xx - lx) / sigma[2]) ** 2)


def paint_binary_spheres(
    shape, world_zyx_list, query_zyx, radius_um=AUX_RADIUS_UM, scale_um=NATIVE_SCALE_UM, origin=None
):
    """``(Z, Y, X)`` float32 0/1 union of 1σ anisotropic ellipsoids at ``world_zyx_list``."""
    Z, Y, X = (int(s) for s in shape)
    g = np.zeros((Z, Y, X), dtype=np.float32)
    if not world_zyx_list:
        return g
    for ell in _ellipsoid_dist2(shape, world_zyx_list, query_zyx, radius_um, scale_um, origin):
        g = np.maximum(g, (ell <= 1.0).astype(np.float32))
    return g


def paint_soft_spheres(
    shape, world_zyx_list, query_zyx, radius_um=AUX_RADIUS_UM, scale_um=NATIVE_SCALE_UM, origin=None
):
    Z, Y, X = (int(s) for s in shape)
    g = np.zeros((Z, Y, X), dtype=np.float32)
    if not world_zyx_list:
        return g
    for ell in _ellipsoid_dist2(shape, world_zyx_list, query_zyx, radius_um, scale_um, origin):
        g = np.maximum(g, np.exp(-0.5 * ell).astype(np.float32))
    return g


def item_has_aux_coords(item):
    return str(item.get("src", "")) in ("geff", "geff_pool", "pseudo", "zebrahub")


def item_sphere_maps(item, padded_shape, radius_um=AUX_RADIUS_UM, soft=False, split_sisters=False, window=None):
    """``((3, Z, Y, X) maps, (3,) mask)`` in padded native voxels, t-1 / t / t+1."""
    padded_shape = tuple(int(s) for s in padded_shape)
    origin, shape = (None, padded_shape)
    if window is not None:
        off, shape = window
        shape = tuple(int(s) for s in shape)
        origin = tuple((o + int(d) for o, d in zip(crop_origin(item["zyx"], padded_shape), off, strict=True)))
    n = 4 if split_sisters else 3
    maps = np.zeros((n,) + shape, dtype=np.float32)
    mask = np.zeros(n, dtype=np.float32)
    if not item_has_aux_coords(item):
        return (maps, mask)
    y = int(item["y"])
    query = item["zyx"]
    self_zyx = [tuple(float(v) for v in query)]
    sisters = as_zyx_list(item.get("t_extra_zyx"))
    frames = [
        as_zyx_list(item.get("prev_zyx")),
        (self_zyx if split_sisters else self_zyx + sisters) if y == 2 else [],
        as_zyx_list(item.get("next_zyx")),
    ]
    if split_sisters:
        frames.append(sisters if y == 2 else [])
    paint = paint_soft_spheres if soft else paint_binary_spheres
    for i, pts in enumerate(frames):
        if not pts:
            continue
        maps[i] = paint(shape, pts, query, radius_um=radius_um, origin=origin)
        if float(maps[i].max()) > 0:
            mask[i] = 1.0
    return (maps, mask)


def item_is_noisy_source(item):
    """True for stage-0 sources whose labels come from the linker/ultrack, not a GEFF"""
    return str(item.get("src", "")) in ("pseudo", "zebrahub")


def downsample_yx_max(maps, factor=2):
    """Max-pool Y and X by ``factor``; Z is unchanged. Never nearest ``[::2]``."""
    maps = np.asarray(maps)
    if maps.ndim != 4:
        raise ValueError(f"maps must be (C, Z, Y, X), got {maps.shape}")
    f = int(factor)
    if maps.shape[2] % f or maps.shape[3] % f:
        raise ValueError(f"Y,X {maps.shape[2:]} not divisible by {f}")
    views = [maps[:, :, i::f, j::f] for i in range(f) for j in range(f)]
    out = views[0].copy()
    for v in views[1:]:
        np.maximum(out, v, out=out)
    return out


def remask_empty_frames(maps, mask):
    """Clear the frame bit when the transformed map has no positive voxel."""
    mask = np.asarray(mask, dtype=np.float32).copy()
    for i in range(maps.shape[0]):
        if float(maps[i].max()) <= 0:
            mask[i] = 0.0
    return mask


def route_class_aware(maps, mask, y, next_div=True, ignore_premitotic_next_b=False):
    """Classic ``(3, Z, Y, X)`` targets + mask -> class-aware ``(6, Z, Y, X)`` targets + mask."""
    maps = np.asarray(maps, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    out = np.zeros((2 * CLASS_AWARE_FRAMES,) + maps.shape[1:], dtype=np.float32)
    out_mask = np.zeros(2 * CLASS_AWARE_FRAMES, dtype=np.float32)
    y = int(y)
    for frame in range(CLASS_AWARE_FRAMES):
        division_type = frame == 2 and y == 1 and bool(next_div) or (frame == 0 and y == 2)
        a, b = (frame, frame + CLASS_AWARE_FRAMES)
        dst, partner = (b, a) if division_type else (a, b)
        out[dst] = maps[frame]
        out_mask[dst] = mask[frame]
        if frame != 1:
            out_mask[partner] = mask[frame]
    if ignore_premitotic_next_b and y == 1 and (not next_div):
        out_mask[2 + CLASS_AWARE_FRAMES] = 0.0
    if maps.shape[0] > CLASS_AWARE_FRAMES:
        out[1 + CLASS_AWARE_FRAMES] = maps[CLASS_AWARE_FRAMES]
        out_mask[1 + CLASS_AWARE_FRAMES] = mask[CLASS_AWARE_FRAMES]
    return (out, out_mask)
