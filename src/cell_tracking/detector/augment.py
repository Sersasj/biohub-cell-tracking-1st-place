import numpy as np


def _map_extra(extra, fn):
    if isinstance(extra, dict):
        return {k: fn(np.asarray(v)) for k, v in extra.items()}
    return [fn(np.asarray(e)) for e in extra]


def augment_geom(img, lbl, rng, flip=False, zflip=False, rot90=False, extra=()):
    """Geometric augs on the (intensity, instance-mask) pair. Flows are recomputed from the"""
    ex = _map_extra(extra, lambda a: a)
    if zflip and rng.random() < 0.5:
        img = img[::-1]
        lbl = lbl[::-1]
        ex = _map_extra(ex, lambda e: e[::-1])
    if flip and rng.random() < 0.5:
        img = img[:, ::-1]
        lbl = lbl[:, ::-1]
        ex = _map_extra(ex, lambda e: e[:, ::-1])
    if flip and rng.random() < 0.5:
        img = img[:, :, ::-1]
        lbl = lbl[:, :, ::-1]
        ex = _map_extra(ex, lambda e: e[:, :, ::-1])
    if rot90:
        ks = (0, 1, 2, 3) if img.shape[-1] == img.shape[-2] else (0, 2)
        k = int(ks[int(rng.integers(0, len(ks)))])
        if k:
            img = np.rot90(img, k, axes=(1, 2))
            lbl = np.rot90(lbl, k, axes=(1, 2))
            ex = _map_extra(ex, lambda e: np.rot90(e, k, axes=(1, 2)))
    return (np.ascontiguousarray(img), np.ascontiguousarray(lbl), _map_extra(ex, np.ascontiguousarray))


def augment_photo(img, rng, intensity=False, gamma=False, blur=False, noise=False, strength=1.0):
    """`strength` scales every photometric range about its no-op value (1.0 = the ranges this"""
    s = float(strength)
    img = img.copy()
    if intensity:
        img = img * rng.uniform(1 - 0.2 * s, 1 + 0.2 * s) + rng.uniform(-0.1 * s, 0.1 * s)
    if gamma:
        lo = float(img.min())
        rng_ = float(img.max() - lo) + 1e-06
        n = (img - lo) / rng_
        img = np.clip(n, 0, 1) ** rng.uniform(1 - 0.3 * s, 1 + 0.5 * s) * rng_ + lo
    if blur and rng.random() < 0.5:
        from scipy.ndimage import gaussian_filter

        img = gaussian_filter(img, sigma=(0, rng.uniform(0.5, 1.2 * s), rng.uniform(0.5, 1.2 * s)))
    if noise:
        sigma = rng.uniform(0.0, 0.08 * s)
        img = img + rng.standard_normal(img.shape, dtype=np.float32) * np.float32(sigma)
    return img.astype(np.float32)
