from __future__ import annotations
import csv
import os
import numpy as np

HARD_NEG_LABEL = 4
FIELDS = ("movie", "t", "z", "y", "x", "p_mother", "match_um", "p_daughter")


def _key(movie, t, zyx):
    return (str(movie), int(t), *(round(float(v), 3) for v in zyx))


def mine_movie(data_dir, movie, det_cache, soon_dir, *, min_p=0.5, match_um=3.0, min_p_daughter=None):
    """Rows for ``movie``'s interphase GEFF items whose matched detection has"""
    from cell_tracking.common.config import SCALE
    from cell_tracking.linker.cache import list_cached_frames, read_frame_cache
    from cell_tracking.linker.soon_cache import read_soon_frame, soon_frame_path
    from cell_tracking.soon.data import geff_items

    items = [
        r
        for r in geff_items(
            data_dir, names=[movie], horizon=1, neg_ratio=10, max_neg_frames=100000, with_daughters=True, neg_pool="all"
        )
        if int(r["y"]) == 0
    ]
    if not items:
        return []
    dets = {}
    for p in list_cached_frames(det_cache, movie):
        c = read_frame_cache(p)
        dets[int(np.asarray(c["frame"]))] = np.asarray(c["coords_native"], float)
    scale = np.asarray(SCALE, float)
    rows = []
    by_t = {}
    for r in items:
        by_t.setdefault(int(r["t"]), []).append(r)
    for t, its in by_t.items():
        pts = dets.get(t)
        s = read_soon_frame(soon_frame_path(soon_dir, movie, t))
        if pts is None or s is None or len(pts) == 0 or (len(s) != len(pts)):
            continue
        q = np.asarray([r["zyx"] for r in its], float)
        d = np.linalg.norm((q[:, None, :] - pts[None]) * scale, axis=2)
        j = d.argmin(1)
        dmin = d[np.arange(len(its)), j]
        for r, jj, dd in zip(its, j, dmin):
            pm, pd = (float(s[jj, 1]), float(s[jj, 2]))
            hard = pm >= min_p or (min_p_daughter is not None and pd >= min_p_daughter)
            if dd <= match_um and hard:
                rows.append(dict(zip(FIELDS, (movie, t, *r["zyx"], pm, float(dd), pd))))
    return rows


def write_rows(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def load_keys(path, max_rows=0):
    """``{key: p_mother}`` from a mined CSV, highest ``p_mother`` first when capped."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: -float(r["p_mother"]))
    if max_rows and max_rows > 0:
        rows = rows[: int(max_rows)]
    return {_key(r["movie"], r["t"], (r["z"], r["y"], r["x"])): float(r["p_mother"]) for r in rows}


def tag_items(items, keys):
    """Set ``hard_neg=True`` on every ``y=0`` item in ``keys``. Returns the count."""
    n = 0
    for r in items:
        if int(r["y"]) == 0 and _key(r["movie"], r["t"], r["zyx"]) in keys:
            r["hard_neg"] = True
            n += 1
    return n
