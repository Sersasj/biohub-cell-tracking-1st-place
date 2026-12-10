import hashlib
import os
from pathlib import Path
import numpy as np
import torch
from cell_tracking.detector.augment import augment_geom
from cell_tracking.common.io import get_pool, load_volume, normalize, pool_xy

REPO_ROOT = Path.cwd()


def _default_mae_cache_dir(data_dir: str) -> Path:
    key = hashlib.sha1(f"{os.path.realpath(data_dir)}|p{get_pool()}|mae".encode()).hexdigest()[:12]
    return REPO_ROOT / "cache" / "unetcellpose_pooled" / f"{key}_p{get_pool()}_mae"


def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.save(f, np.ascontiguousarray(arr))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class MAEVolumeDataset(torch.utils.data.Dataset):
    """Unlabeled volumes: ``load_volume`` / ``pool_xy`` / ``normalize``, then optional D4."""

    def __init__(self, data_dir, samples, train=True, seed=0, patch=None, cache_frames=128, frame_cache_dir=False):
        self.data_dir = str(data_dir)
        self.samples = list(samples)
        self.train = bool(train)
        self.seed = int(seed)
        self.patch = None if patch is None else tuple(int(p) for p in patch)
        self.epoch = 0
        self.cache_frames = int(cache_frames)
        if frame_cache_dir is False or frame_cache_dir == "":
            self.frame_cache_dir = None
        elif frame_cache_dir is True or frame_cache_dir is None:
            self.frame_cache_dir = _default_mae_cache_dir(self.data_dir)
        else:
            self.frame_cache_dir = Path(frame_cache_dir)
        from cell_tracking.detector.data_utils import _LRU

        self._lru = _LRU(self.cache_frames)

    def __len__(self):
        return len(self.samples)

    def _cache_path(self, name, t) -> Path | None:
        if self.frame_cache_dir is None:
            return None
        return self.frame_cache_dir / name / f"img_t{int(t)}.npy"

    def _load(self, name, t):
        key = (name, int(t))
        hit = self._lru.get(key, default=None)
        if hit is not None:
            return np.asarray(hit)
        path = self._cache_path(name, t)
        if path is not None and path.exists():
            try:
                img = np.load(path, mmap_mode="r")
                if img.dtype != np.float32:
                    img = normalize(img)
                self._lru[key] = img
                return np.asarray(img)
            except Exception:
                pass
        vol = load_volume(os.path.join(self.data_dir, name + ".zarr"), t)
        img = normalize(pool_xy(vol))
        if path is not None:
            try:
                _atomic_npy(path, img)
                if path.exists():
                    img = np.load(path, mmap_mode="r")
            except Exception as e:
                print(f"mae frame cache write failed for {path}: {type(e).__name__}: {e}", flush=True)
        self._lru[key] = img
        return np.asarray(img)

    def _rng(self, i):
        info = torch.utils.data.get_worker_info()
        wid = 0 if info is None else info.id
        return np.random.default_rng([self.seed, int(self.epoch), int(i), int(wid)])

    def _fit_patch(self, img, rng):
        if self.patch is None:
            return img
        pz, py, px = self.patch
        z, y, x = img.shape
        out = np.zeros((pz, py, px), dtype=np.float32)
        src = np.zeros((max(z, pz), max(y, py), max(x, px)), dtype=np.float32)
        src[:z, :y, :x] = img

        def start(dim, p):
            if dim <= p:
                return 0
            return int(rng.integers(0, dim - p + 1)) if self.train else (dim - p) // 2

        z0, y0, x0 = (start(src.shape[0], pz), start(src.shape[1], py), start(src.shape[2], px))
        out[:] = src[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]
        return out

    def __getitem__(self, i):
        name, t = self.samples[i]
        img = self._load(name, t)
        rng = self._rng(i)
        if self.train:
            dummy = np.zeros(img.shape, np.uint8)
            img, _, _ = augment_geom(img, dummy, rng, flip=True, zflip=False, rot90=True)
        img = self._fit_patch(np.ascontiguousarray(img), rng)
        return torch.from_numpy(np.ascontiguousarray(img[None]))


def discover_cube_frames(cube_dir):
    """[(name, t)] for a pre-cut cube corpus laid out as ``<dir>/<name>/img_t<t>.npy``."""
    root = Path(cube_dir)
    if not root.is_dir():
        raise SystemExit(f"--extra-cube-dir {cube_dir} is not a directory")
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("img_t*.npy")):
            t = f.stem[len("img_t") :]
            if t.isdigit():
                out.append((d.name, int(t)))
    if not out:
        raise SystemExit(f"--extra-cube-dir {cube_dir} contains no <name>/img_t<N>.npy cubes")
    return out
