"""Per-detection soon-to-divide scores, stored beside the edge feature cache."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np

SOON_KEY = "soon"
SOON_DAUGHTER_KEY = "soon_daughter"
SOON_ALL_KEY = "soon_all"
SOON_HIDDEN_KEY = "soon_hidden"
SOON_HIDDEN_PRED_KEY = "soon_hidden_pred"
INTERPHASE_COL, MOTHER_COL, DAUGHTER_COL = (0, 1, 2)
SOON_KEYS = (SOON_KEY, SOON_DAUGHTER_KEY, SOON_ALL_KEY, SOON_HIDDEN_KEY, SOON_HIDDEN_PRED_KEY)
SOON_META_NAME = "soon_meta.json"


def soon_frame_path(soon_dir: Path | str, movie: str, frame: int) -> Path:
    return Path(soon_dir) / movie / f"frame_{int(frame):04d}.npy"


def soon_hidden_frame_path(soon_dir: Path | str, movie: str, frame: int) -> Path:
    return Path(soon_dir) / movie / f"frame_{int(frame):04d}_hidden.npy"


def soon_hidden_pred_frame_path(soon_dir: Path | str, movie: str, frame: int) -> Path:
    return Path(soon_dir) / movie / f"frame_{int(frame):04d}_hidden_pred.npy"


def soon_meta_path(soon_dir: Path | str) -> Path:
    return Path(soon_dir) / SOON_META_NAME


def read_soon_meta(soon_dir: Path | str) -> dict:
    path = soon_meta_path(soon_dir)
    return {} if not path.is_file() else json.loads(path.read_text())


def soon_hidden_dim(soon_dir: Path | str) -> int | None:
    """``D`` for a sidecar built with ``--emit-hidden``, or None if it carries none."""
    got = read_soon_meta(soon_dir).get("hidden_dim")
    return None if got is None else int(got)


def soon_hidden_two_role(soon_dir: Path | str) -> bool:
    """Whether this sidecar carries the predicted array beside the observed one."""
    return bool(read_soon_meta(soon_dir).get("hidden_two_role", False))


def read_soon_hidden_frame(path: Path | str) -> np.ndarray | None:
    path = Path(path)
    return None if not path.is_file() else np.load(path)


def read_soon_hidden_pred_frame(path: Path | str) -> np.ndarray | None:
    return read_soon_hidden_frame(path)


def write_soon_frame(path: Path | str, scores: np.ndarray) -> None:
    """Write a ``(N,)`` binary or ``(N, 3)`` 3-class sidecar frame."""
    s = np.asarray(scores, dtype=np.float32)
    if s.ndim == 2 and s.shape[1] != 3:
        raise ValueError(f"multiclass sidecar must be (N, 3) [interphase, mother, daughter], got {s.shape}")
    if s.ndim not in (1, 2):
        raise ValueError(f"sidecar must be (N,) or (N, 3), got {s.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, s)


def read_soon_frame(path: Path | str) -> np.ndarray | None:
    path = Path(path)
    return None if not path.is_file() else np.load(path)


def attach_soon(
    cache: dict, scores: np.ndarray, hidden: np.ndarray | None = None, hidden_pred: np.ndarray | None = None
) -> dict:
    """Return *cache* carrying per-detection scores under ``soon`` (and ``soon_daughter``)."""
    s = np.asarray(scores, dtype=np.float32)
    n = int(np.asarray(cache["coords_native"]).shape[0])
    out = dict(cache)
    if s.ndim == 3:
        if s.shape[1] != n or s.shape[2] != 3:
            raise ValueError(f"soon scores {s.shape} do not match {n} cached detections")
        mean = s.mean(axis=0)
        out[SOON_KEY] = np.ascontiguousarray(mean[:, MOTHER_COL])
        out[SOON_DAUGHTER_KEY] = np.ascontiguousarray(mean[:, DAUGHTER_COL])
        out[SOON_ALL_KEY] = np.ascontiguousarray(s)
    elif s.shape == (n,):
        out[SOON_KEY] = s
    elif s.shape == (n, 3):
        out[SOON_KEY] = np.ascontiguousarray(s[:, MOTHER_COL])
        out[SOON_DAUGHTER_KEY] = np.ascontiguousarray(s[:, DAUGHTER_COL])
        out[SOON_ALL_KEY] = np.ascontiguousarray(s)
    else:
        raise ValueError(f"soon scores {s.shape} do not match {n} cached detections")
    for key, arr in ((SOON_HIDDEN_KEY, hidden), (SOON_HIDDEN_PRED_KEY, hidden_pred)):
        if arr is None:
            continue
        h = np.asarray(arr, dtype=np.float32)
        if h.ndim != 2 or h.shape[0] != n:
            raise ValueError(f"soon hidden states {h.shape} do not match {n} cached detections")
        out[key] = np.ascontiguousarray(h)
    return out


def attach_soon_from_dir(
    cache: dict,
    soon_dir: Path | str | list | tuple,
    movie: str,
    with_hidden: bool = False,
    with_hidden_pred: bool = False,
    routing: str = "shared",
) -> dict:
    """Attach the sidecar frame matching *cache*'s own frame index."""
    dirs = list(soon_dir) if isinstance(soon_dir, (list, tuple)) else [soon_dir]
    if not dirs:
        raise ValueError("soon_dir is empty")
    routing = str(routing)
    if routing not in ("shared", "matched"):
        raise ValueError(f"routing must be 'shared' or 'matched', got {routing!r}")
    frame = int(np.asarray(cache["frame"]))
    if len(dirs) == 1:
        path = soon_frame_path(dirs[0], movie, frame)
        scores = read_soon_frame(path)
        if scores is None:
            raise FileNotFoundError(f"no soon sidecar at {path}")
        hidden = None
        if with_hidden:
            hpath = soon_hidden_frame_path(dirs[0], movie, frame)
            hidden = read_soon_hidden_frame(hpath)
            if hidden is None:
                raise FileNotFoundError(f"no soon hidden sidecar at {hpath}; rebuild the sidecar with --emit-hidden")
        hidden_pred = None
        if with_hidden_pred:
            ppath = soon_hidden_pred_frame_path(dirs[0], movie, frame)
            hidden_pred = read_soon_hidden_pred_frame(ppath)
            if hidden_pred is None:
                raise FileNotFoundError(
                    f"no predicted soon hidden sidecar at {ppath}; rebuild the sidecar with build_lejepa_sidecar.py --two-role"
                )
        return attach_soon(cache, scores, hidden=hidden, hidden_pred=hidden_pred)
    if with_hidden or with_hidden_pred:
        raise ValueError("hidden soon attach is single-dir only")
    parts = []
    for d in dirs:
        path = soon_frame_path(d, movie, frame)
        sc = read_soon_frame(path)
        if sc is None:
            raise FileNotFoundError(f"no soon sidecar at {path}")
        parts.append(np.asarray(sc, dtype=np.float32))
    stacked = np.stack(parts, axis=0)
    if routing == "shared":
        return attach_soon(cache, stacked.mean(axis=0))
    return attach_soon(cache, stacked)


SISTER_PAD_KEY = np.int64(1) << np.int64(62)


