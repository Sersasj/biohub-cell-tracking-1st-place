from __future__ import annotations
import numpy as np
from cell_tracking.linker.cache import read_frame_cache
from cell_tracking.common.io import load_volume, normalize


def _tmax(zarr_path: str) -> int:
    import zarr

    return int(zarr.open(zarr_path, mode="r")["0"].shape[0])


class _VolumeWindow:
    """Normalised volumes for one movie, each loaded once as the frame index advances."""

    def __init__(self, zarr_path: str, n_t: int):
        self.zarr_path = zarr_path
        self.n_t = int(n_t)
        self._vols: dict[int, np.ndarray] = {}

    def get(self, frame: int) -> np.ndarray:
        f = int(frame)
        if f not in self._vols:
            self._vols[f] = normalize(load_volume(self.zarr_path, f))
        return self._vols[f]

    def window(self, frame: int, stride: int = 1):
        """``(prev, vol, nxt)`` at +/- *stride*."""
        f, s = (int(frame), int(stride))
        vol = self.get(f)
        prev = self.get(f - s) if 0 <= f - s < self.n_t else vol
        nxt = self.get(f + s) if 0 <= f + s < self.n_t else vol
        return (prev, vol, nxt)

    def evict(self, frame: int, keep: int = 1) -> None:
        """Drop volumes no later window can ask for (frames advance monotonically)."""
        self._vols = {k: v for k, v in self._vols.items() if k >= int(frame) - int(keep)}


def _coords_at(cache_dir, movie, paths, frame_idx):
    if frame_idx < 0 or frame_idx >= len(paths):
        return np.zeros((0, 3), dtype=np.float64)
    raw = read_frame_cache(paths[frame_idx])
    return np.asarray(raw["coords_native"], dtype=np.float64)
