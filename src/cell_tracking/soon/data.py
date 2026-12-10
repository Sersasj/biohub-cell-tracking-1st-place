from __future__ import annotations
from cell_tracking.soon.crops import (
    CROP_SIZE,
    as_zyx_list,
    crop_around,
    make_gaussian_channel,
    native_crop_size,
    pool_xy_blocks,
    pooled_gaussian_centre,
    pooled_scale_um,
)
import os
import numpy as np
import torch
import torch.nn.functional as F


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def embryo_of(name):
    """``44b6_0db75fae`` → ``44b6``. Movie names are ``{embryo}_{hash}``."""
    return str(name).split("_", 1)[0]


def split_items_by_movie(items, holdout):
    """Hold out whole movies. ``(train, val, how)``."""
    hold = {str(m) for m in holdout}
    items = list(items)
    train = [r for r in items if str(r["movie"]) not in hold]
    val = [r for r in items if str(r["movie"]) in hold]
    return (train, val, f"{len(hold)} movies")


def split_items(items, val_frac=0.2, seed=0, mode="auto", val_embryo=None):
    """Split soon/not crop records into train and val."""
    items = list(items)
    embryos = sorted({embryo_of(r["movie"]) for r in items})
    if mode in ("auto", "embryo") and len(embryos) >= (1 if mode == "embryo" else 2):
        val_emb = str(val_embryo or embryos[-1])
        train = [r for r in items if embryo_of(r["movie"]) != val_emb]
        val = [r for r in items if embryo_of(r["movie"]) == val_emb]
        if train and val:
            return (train, val, f"embryo {val_emb}")
        if mode == "embryo":
            raise ValueError(f"embryo holdout {val_emb!r} leaves one side empty")
    frames = sorted({(r["movie"], int(r["t"])) for r in items})
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(frames) * float(val_frac))))
    n_val = min(n_val, max(1, len(frames) - 1)) if len(frames) > 1 else 0
    if n_val <= 0:
        return (items, [], "no val")
    val_keys = {frames[int(i)] for i in rng.choice(len(frames), size=n_val, replace=False)}
    train = [r for r in items if (r["movie"], int(r["t"])) not in val_keys]
    val = [r for r in items if (r["movie"], int(r["t"])) in val_keys]
    return (train, val, f"{n_val} frames ({100 * float(val_frac):.0f}% val)")


def class_log_prior(items, num_classes):
    """``(num_classes,)`` log class frequencies, for logit-adjusted training."""
    counts = np.zeros(int(num_classes), dtype=np.float64)
    for r in items:
        counts[int(r["y"])] += 1.0
    counts = np.maximum(counts, 1.0)
    return np.log(counts / counts.sum()).astype(np.float32)


def geff_items(
    data_dir,
    names=None,
    *,
    horizon=1,
    neg_ratio=10,
    max_neg_frames=400,
    with_daughters=False,
    rng=None,
    neg_pool="ratio",
    det_cache_dir=None,
    det_cache_missing="error",
    cand_own_match_um=0.0,
    pos_sites=False,
    pos_match_margin_um=None,
    stride2=False,
    stride3=False,
    stride_multi_prev_max_offset=None,
    stride_multi_next_max_offset=None,
):
    """``[{movie, t, zyx, y, src}]`` straight off GEFF node coordinates — no mask needed."""
    if det_cache_missing not in ("error", "geff"):
        raise ValueError(f"det_cache_missing must be 'error' or 'geff', got {det_cache_missing!r}")
    import glob
    from cell_tracking.common.tracks import read_geff
    from cell_tracking.soon.divisions import gt_divisions
    from cell_tracking.soon.labels import IGNORE_DT, POST_DIV_FRAMES

    if rng is None:
        rng = np.random.default_rng(0)
    wanted = None if names is None else {str(n) for n in names}
    (pos, daughters, neg_by_frame) = ([], [], {})
    n_frozen_total = 0
    det_neg_stats = {}
    pos_site_stats = {}
    stride2_stats = {}
    stride3_stats = {}
    prev_max = int(stride_multi_prev_max_offset or (3 if stride3 else 2 if stride2 else 1))
    next_max = int(stride_multi_next_max_offset or (3 if stride3 else 2 if stride2 else 1))
    if prev_max < 1 or next_max < 1:
        raise ValueError("stride multi offsets must be >= 1")
    for geff in sorted(glob.glob(os.path.join(str(data_dir), "*.geff"))):
        name = os.path.basename(geff)[: -len(".geff")]
        if wanted is not None and name not in wanted:
            continue
        try:
            gt = read_geff(geff)
        except Exception:
            continue
        row = {int(i): r for (r, i) in enumerate(gt.node_ids)}
        parent = {row[int(c)]: row[int(p)] for (p, c) in gt.edges}
        kids = {}
        for a, b in gt.edges:
            kids.setdefault(row[int(a)], []).append(row[int(b)])

        def zyx_of(r):
            return (float(gt.node_z[r]), float(gt.node_y[r]), float(gt.node_x[r]))

        from cell_tracking.soon.candidates import (
            add_detection_negatives,
            detections_by_time,
            frozen_frame_pairs,
            frozen_pairs_from_detections,
            lineage_zyx,
            mask_frozen_candidates,
            nodes_by_time,
        )

        by_t = nodes_by_time(gt)
        det_by_t = {}
        if det_cache_dir is not None:
            det_by_t = detections_by_time(det_cache_dir, name)
            if not det_by_t and det_cache_missing == "error":
                raise FileNotFoundError(f"{det_cache_dir}: no cached frames for {name}")
        if det_by_t:
            frozen = frozen_pairs_from_detections(det_by_t)
        elif det_cache_dir is not None:
            print(
                f"[det-cache-missing] {name}: no cached detections, labelled candidates + GEFF frozen pairs", flush=True
            )
            frozen = frozen_frame_pairs(by_t)
        else:
            frozen = frozen_frame_pairs(by_t)
        n_frozen_total += len(frozen)

        def geff_rec(r, y, src="geff"):
            t = int(gt.node_t[r])
            d = {"movie": name, "t": t, "zyx": zyx_of(r), "y": int(y), "src": src, "frozen": bool(t in frozen)}
            d.update(lineage_zyx(gt, parent, kids, r, nodes_by_t=by_t, crop_size=(16, 48, 48)))
            add_detection_negatives(
                d, det_by_t, crop_size=(16, 48, 48), own_match_um=cand_own_match_um, stats=det_neg_stats
            )
            if pos_sites:
                from cell_tracking.soon.candidates import POS_MATCH_MARGIN_UM, add_positive_sites

                add_positive_sites(
                    d,
                    det_by_t,
                    frozen,
                    margin_um=POS_MATCH_MARGIN_UM if pos_match_margin_um is None else pos_match_margin_um,
                    stats=pos_site_stats,
                )
            if stride2:
                from cell_tracking.soon.candidates import POS_MATCH_MARGIN_UM, add_positive_sites, lineage_at_stride

                s2 = lineage_at_stride(gt, parent, kids, r, 2, nodes_by_t=by_t, crop_size=(16, 48, 48))
                if s2["next_zyx"] is not None and (t in frozen or t + 1 in frozen):
                    (s2["next_zyx"], s2["cand_next_zyx"]) = (None, [])
                if s2["prev_zyx"] is not None and (t - 1 in frozen or t - 2 in frozen):
                    (s2["prev_zyx"], s2["cand_prev_zyx"]) = (None, [])
                for key, val in s2.items():
                    d[key.replace("prev", "prev2").replace("next", "next2")] = val
                add_detection_negatives(d, det_by_t, crop_size=(16, 48, 48), own_match_um=cand_own_match_um, stride=2)
                if pos_sites:
                    add_positive_sites(
                        d,
                        det_by_t,
                        frozen,
                        stride=2,
                        margin_um=POS_MATCH_MARGIN_UM if pos_match_margin_um is None else pos_match_margin_um,
                    )
                d["has_stride2"] = s2["prev_zyx"] is not None or s2["next_zyx"] is not None
                d["has_prev2"] = s2["prev_zyx"] is not None
                d["has_next2"] = s2["next_zyx"] is not None
                entry = stride2_stats.setdefault(int(y), [0, 0, 0, 0])
                entry[0] += 1
                entry[1] += int(s2["prev_zyx"] is not None)
                entry[2] += int(s2["next_zyx"] is not None)
                entry[3] += int(s2["next_zyx"] is not None and len(s2["next_zyx"]) >= 2)
            if stride3:
                from cell_tracking.soon.candidates import POS_MATCH_MARGIN_UM, add_positive_sites, lineage_at_stride

                s3 = lineage_at_stride(gt, parent, kids, r, 3, nodes_by_t=by_t, crop_size=(16, 48, 48))
                if s3["next_zyx"] is not None and any(f in frozen for f in (t, t + 1, t + 2)):
                    (s3["next_zyx"], s3["cand_next_zyx"]) = (None, [])
                if s3["prev_zyx"] is not None and any(f in frozen for f in (t - 1, t - 2, t - 3)):
                    (s3["prev_zyx"], s3["cand_prev_zyx"]) = (None, [])
                for key, val in s3.items():
                    d[key.replace("prev", "prev3").replace("next", "next3")] = val
                add_detection_negatives(d, det_by_t, crop_size=(16, 48, 48), own_match_um=cand_own_match_um, stride=3)
                if pos_sites:
                    add_positive_sites(
                        d,
                        det_by_t,
                        frozen,
                        stride=3,
                        margin_um=POS_MATCH_MARGIN_UM if pos_match_margin_um is None else pos_match_margin_um,
                    )
                d["has_prev3"] = s3["prev_zyx"] is not None
                d["has_next3"] = s3["next_zyx"] is not None
                entry3 = stride3_stats.setdefault(int(y), [0, 0, 0, 0])
                entry3[0] += 1
                entry3[1] += int(s3["prev_zyx"] is not None)
                entry3[2] += int(s3["next_zyx"] is not None)
                entry3[3] += int(s3["next_zyx"] is not None and len(s3["next_zyx"]) >= 2)
            for k in range(2, max(prev_max, next_max) + 1):
                if k > prev_max:
                    d[f"has_prev{k}"] = False
                if k > next_max:
                    d[f"has_next{k}"] = False
            return mask_frozen_candidates(d, frozen)

        (soon_rows, drop_rows, daughter_rows) = (set(), set(), set())
        for t_div, mother, children in gt_divisions(gt):
            soon_rows.add(int(mother))
            r = int(mother)
            for dt in range(1, max(IGNORE_DT) + 1):
                pr = parent.get(r)
                if pr is None or int(gt.node_t[pr]) != int(t_div) - dt:
                    break
                (soon_rows if dt <= int(horizon) else drop_rows).add(int(pr))
                r = int(pr)
            for ch in children:
                c = int(ch)
                for step in range(int(POST_DIV_FRAMES)):
                    if with_daughters and step == 0:
                        daughter_rows.add(c)
                    else:
                        drop_rows.add(c)
                    nxt = [k for k in kids.get(c, []) if int(gt.node_t[k]) == int(gt.node_t[c]) + 1]
                    if len(nxt) != 1:
                        break
                    c = int(nxt[0])
        soon_rows -= drop_rows | daughter_rows
        for r in sorted(soon_rows):
            pos.append(geff_rec(r, 1))
        for r in sorted(daughter_rows):
            daughters.append(geff_rec(r, 2))
        for r, cs in kids.items():
            t = int(gt.node_t[r])
            if len([c for c in cs if int(gt.node_t[c]) == t + 1]) != 1:
                continue
            if r in soon_rows or r in daughter_rows or r in drop_rows:
                continue
            rec = geff_rec(r, 0)
            rec["t"] = t
            neg_by_frame.setdefault((name, t), []).append(rec)
    print(
        f"frozen frame pairs: {n_frozen_total} ({('detections' if det_cache_dir is not None else 'geff coordinates')})",
        flush=True,
    )
    names = {0: "interphase", 1: "mother", 2: "daughter"}
    for y, (n_items, n_prev, n_next, n_two) in sorted(stride2_stats.items()):
        print(
            f"stride-2 views {names.get(y, y)}: {n_items} items, prev complete {n_prev} ({n_prev / max(n_items, 1):.1%}), next complete {n_next} ({n_next / max(n_items, 1):.1%}), next with >=2 descendants {n_two}",
            flush=True,
        )
    for y, (n_items, n_prev, n_next, n_two) in sorted(stride3_stats.items()):
        print(
            f"stride-3 views {names.get(y, y)}: {n_items} items, prev complete {n_prev} ({n_prev / max(n_items, 1):.1%}), next complete {n_next} ({n_next / max(n_items, 1):.1%}), next with >=2 descendants {n_two}",
            flush=True,
        )
    for (y, direction), (matched, fallback) in sorted(pos_site_stats.items()):
        total = matched + fallback
        print(
            f"positive sites {names.get(y, y)}/{direction}: {matched} detection-matched, {fallback} GEFF fallback ({matched / max(total, 1):.1%} matched)",
            flush=True,
        )
    if det_neg_stats:
        for (y, direction), (kept, dropped) in sorted(det_neg_stats.items()):
            total = kept + dropped
            print(
                f"detection negatives {names.get(y, y)}/{direction}: kept {kept}, dropped as a positive's own detection {dropped} ({dropped / total:.1%} of {total}; own_match_um={cand_own_match_um:g})"
                if total
                else f"detection negatives {names.get(y, y)}/{direction}: none",
                flush=True,
            )
    want = int((len(pos) + len(daughters)) * float(neg_ratio))
    (neg, pool) = sample_negatives(neg_by_frame, want, max_neg_frames, rng, keep_pool=neg_pool == "all")
    return pos + daughters + neg + pool


def sample_negatives(neg_by_frame, want, max_neg_frames, rng, keep_pool=False):
    """Draw ``want`` negatives from at most ``max_neg_frames`` frames. ``(sampled, pool)``,"""
    frames = sorted(neg_by_frame)
    order = rng.permutation(len(frames))
    (neg, used) = ([], 0)
    for k in order:
        if len(neg) >= want or used >= int(max_neg_frames):
            break
        neg.extend(neg_by_frame[frames[int(k)]])
        used += 1
    if len(neg) > want:
        pick = rng.choice(len(neg), size=want, replace=False)
        neg = [neg[int(i)] for i in np.atleast_1d(pick)]
    if not keep_pool:
        return (neg, [])
    chosen = {id(r) for r in neg}
    pool = [dict(r, src="geff_pool") for rs in neg_by_frame.values() for r in rs if id(r) not in chosen]
    return (neg, pool)


def norm_table_path(norm_dir, movie):
    return os.path.join(str(norm_dir), f"{movie}.npy")


def _norm_table(args):
    """``(T, 2)`` float64 ``norm_bounds`` of every frame of one movie, saved to disk."""
    import zarr

    from cell_tracking.common.io import load_volume, norm_bounds

    data_dir, movie, norm_dir = args
    zp = os.path.join(str(data_dir), f"{movie}.zarr")
    n_t = int(zarr.open(zp, mode="r")["0"].shape[0])
    table = np.asarray([norm_bounds(load_volume(zp, t)) for t in range(n_t)], dtype=np.float64)
    tmp = norm_table_path(norm_dir, movie) + ".tmp.npy"
    np.save(tmp, table)
    os.replace(tmp, norm_table_path(norm_dir, movie))
    return movie


def build_norm_tables(data_dir, movies, norm_dir, num_workers=1):
    """Write the per-frame normalization bounds of ``movies`` missing from ``norm_dir``."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    os.makedirs(str(norm_dir), exist_ok=True)
    todo = sorted({str(m) for m in movies if not os.path.exists(norm_table_path(norm_dir, m))})
    print(f"norm tables: {len(todo)} movies -> {norm_dir}", flush=True)
    args = [(data_dir, m, norm_dir) for m in todo]
    with ProcessPoolExecutor(max_workers=max(1, int(num_workers)), mp_context=mp.get_context("forkserver")) as ex:
        for k, _ in enumerate(ex.map(_norm_table, args), 1):
            if k % 20 == 0 or k == len(todo):
                print(f"norm tables: {k}/{len(todo)}", flush=True)


class _FrameWindow:
    """Raw native frames and their normalization bounds, keeping the last ``keep`` frames"""

    def __init__(self, data_dir, keep, norm_dir=None):
        from collections import OrderedDict

        (self.data_dir, self.keep, self.norm_dir) = (str(data_dir), int(keep), norm_dir)
        (self.frames, self.n_t, self.tables) = (OrderedDict(), {}, {})

    def _open(self, movie, zp):
        import zarr

        self.n_t[movie] = int(zarr.open(zp, mode="r")["0"].shape[0])
        path = norm_table_path(self.norm_dir, movie) if self.norm_dir else None
        table = np.load(path) if path and os.path.exists(path) else None
        if table is not None and len(table) != self.n_t[movie]:
            raise ValueError(f"{path}: {len(table)} frames, movie has {self.n_t[movie]}")
        self.tables[movie] = table

    def __call__(self, movie, t):
        """``(raw frame, lo, hi)``."""
        from cell_tracking.common.io import load_volume, norm_bounds

        zp = os.path.join(self.data_dir, f"{movie}.zarr")
        if movie not in self.n_t:
            self._open(movie, zp)
        key = (movie, max(0, min(self.n_t[movie] - 1, int(t))))
        if key in self.frames:
            self.frames.move_to_end(key)
        else:
            raw = load_volume(zp, key[1])
            table = self.tables[movie]
            (lo, hi) = (float(v) for v in table[key[1]]) if table is not None else norm_bounds(raw)
            self.frames[key] = (raw, lo, hi)
            if len(self.frames) > self.keep:
                self.frames.popitem(last=False)
        return self.frames[key]

    def normalized(self, movie, t):
        from cell_tracking.common.io import apply_norm

        return apply_norm(*self(movie, t))


def _cut_intensity(out, rec, frame, cut_size, half, xy_pool):
    """Write the ``2*half+1`` intensity frames of ``rec`` into ``out`` (n_int, *big)."""
    from cell_tracking.common.io import apply_norm

    (m, t, zyx) = (rec["movie"], int(rec["t"]), rec["zyx"])
    for c, dt in enumerate(range(-half, half + 1)):
        (raw, lo, hi) = frame(m, t + dt)
        crop = apply_norm(crop_around(raw, zyx, size=cut_size, pad_value=np.nan), lo, hi)
        out[c] = pool_xy_blocks(np.nan_to_num(crop, copy=False, nan=0.0), xy_pool)


def _cut_crops_chunk(args):
    """Worker body for the parallel path of :func:`cut_crops`: cuts one contiguous,"""
    (chunk, data_dir, cut_size, half, n_int, big, xy_pool, norm_dir) = args
    frame = _FrameWindow(data_dir, keep=n_int + 1, norm_dir=norm_dir)
    out_chunk = np.zeros((len(chunk), n_int) + big, dtype=np.float16)
    for pos, (_, rec) in enumerate(chunk):
        _cut_intensity(out_chunk[pos], rec, frame, cut_size, half, xy_pool)
    return ([i for (i, _) in chunk], out_chunk)


CUT_CHUNK = 256


def cut_crops(
    items,
    data_dir,
    crop_size=CROP_SIZE,
    margin=(0, 0, 0),
    temporal=False,
    device="cuda",
    verbose=True,
    window=None,
    out=None,
    xy_pool=1,
    num_workers=1,
    norm_dir=None,
    chunk_size=None,
):
    """``(N, C, Z+2mz, Y+2my, X+2mx)`` float16."""
    xy_pool = int(xy_pool)
    if window is not None:
        window = int(window)
        if window < 1 or window % 2 == 0:
            raise ValueError(f"window must be a positive odd int, got {window!r}")
        n_int = window
    else:
        n_int = 3 if temporal else 1
    half = (n_int - 1) // 2
    with_mask = None is not None
    in_ch = n_int + (1 if with_mask else 0)
    big = tuple(int(c) + 2 * int(m) for (c, m) in zip(crop_size, margin))
    want_shape = (len(items), in_ch) + big
    if out is None:
        out = np.zeros(want_shape, dtype=np.float16)
    elif tuple(out.shape) != want_shape:
        raise ValueError(f"cut_crops: out.shape {tuple(out.shape)} != expected {want_shape}")
    order = sorted(range(len(items)), key=lambda i: (items[i]["movie"], int(items[i]["t"])))
    cut_size = native_crop_size(big, xy_pool)
    chunk_size = max(1, int(chunk_size or CUT_CHUNK))
    num_workers = max(1, min(int(num_workers), -(-len(order) // chunk_size)))
    if num_workers > 1 and None is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        chunks = [[(i, items[i]) for i in order[s : s + chunk_size]] for s in range(0, len(order), chunk_size)]
        args = [(chunk, data_dir, cut_size, half, n_int, big, xy_pool, norm_dir) for chunk in chunks]
        done = 0
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp.get_context("forkserver")) as ex:
            for idxs, arr in ex.map(_cut_crops_chunk, args):
                out[idxs] = arr
                done += len(idxs)
                if verbose and (done == len(items) or len(chunks) < 20 or done % (20 * chunk_size) == 0):
                    print(f"cut_crops: {done}/{len(items)} crops ({num_workers} workers)", flush=True)
        if verbose:
            print(f"cut_crops: {len(items)} crops cut ({out.nbytes / 1000000000.0:.2f} GB, in_ch={in_ch})", flush=True)
        return out
    frame = _FrameWindow(data_dir, keep=n_int + 1, norm_dir=norm_dir)
    mask_memo = {}
    fsm = None
    if with_mask:
        from cell_tracking.detector.inference import load_unetcellpose

        fsm = None if hasattr(None, "net") else load_unetcellpose(str(None), device=device)
        fsm.net.eval()

    def _get_mask(movie, t):
        key = (movie, int(t))
        if key not in mask_memo:
            seg_p = os.path.join("seg_out", "cache", f"segview_{movie}_t{int(t)}.npz")
            if os.path.exists(seg_p):
                mask_memo[key] = np.load(seg_p)["seg"]
            else:
                cache_dir = os.path.join("seg_out", "cache", "unetcellpose_masks")
                os.makedirs(cache_dir, exist_ok=True)
                mask_file = os.path.join(cache_dir, f"{movie}_t{int(t)}.npz")
                if os.path.exists(mask_file):
                    mask_memo[key] = np.load(mask_file)["seg"]
                else:
                    vol = frame.normalized(movie, t)
                    m = decode_native_masks(fsm, vol, device=device)
                    u16 = np.ascontiguousarray(m, dtype=np.uint16)
                    np.savez_compressed(mask_file, seg=u16)
                    mask_memo[key] = u16
        return mask_memo[key]

    for k, i in enumerate(order):
        rec = items[i]
        (m, t) = (rec["movie"], int(rec["t"]))
        zyx = rec["zyx"]
        _cut_intensity(out[i], rec, frame, cut_size, half, xy_pool)
        if with_mask:
            masks = _get_mask(m, t)
            (cz, cy, cx) = (int(round(zyx[0])), int(round(zyx[1])), int(round(zyx[2])))
            (Z, Y, X) = masks.shape
            cz = min(max(0, cz), Z - 1)
            cy = min(max(0, cy), Y - 1)
            cx = min(max(0, cx), X - 1)
            inst = int(masks[cz, cy, cx])
            if inst == 0:
                sub = masks[
                    max(0, cz - 2) : min(Z, cz + 3), max(0, cy - 2) : min(Y, cy + 3), max(0, cx - 2) : min(X, cx + 3)
                ]
                vals = sub[sub > 0]
                if len(vals) > 0:
                    inst = int(np.bincount(vals).argmax())
            bin_mask = (masks == inst).astype(np.float32) if inst > 0 else np.zeros_like(masks, dtype=np.float32)
            c_mask = crop_around(bin_mask, zyx, size=big)
            out[i, in_ch - 1] = c_mask
        if len(mask_memo) > 12:
            mask_memo.clear()
        if verbose and (k + 1) % 100 == 0:
            print(f"cut_crops: {k + 1}/{len(items)} crops", flush=True)
    if verbose:
        print(f"cut_crops: {len(items)} crops cut ({out.nbytes / 1000000000.0:.2f} GB, in_ch={in_ch})", flush=True)
    return out


def teacher_origin_even(o, off, margin):
    o = np.asarray(o, dtype=np.float64).copy()
    off = np.asarray(off, dtype=np.float64)
    m = np.asarray(margin, dtype=np.float64)
    for a in (1, 2):
        if int(round(o[a] - off[a])) % 2 == 0:
            continue
        for step in (-1.0, 1.0):
            if 0 <= o[a] + step <= 2 * m[a]:
                o[a] += step
                break
        else:
            return None
    return o


def augment_view(view, flips, rot_k):
    """Apply ``PrecutCropDataset``'s flips (Z, Y, X) then ``rot90(rot_k)`` in (Y, X) to a"""
    v = view
    for a in range(3):
        if flips[a]:
            v = np.flip(v, axis=a + 1)
    if rot_k:
        v = np.rot90(v, rot_k, axes=(2, 3))
    return np.ascontiguousarray(v)


def aug_shift(s, flips, rot_k):
    """Displacement ``s`` (Z, Y, X) between two crops of one volume, after both get the same"""
    s = np.asarray(s, dtype=np.float64).copy()
    for a in range(3):
        if flips[a]:
            s[a] = -s[a]
    for _ in range(int(rot_k) % 4):
        (s[1], s[2]) = (-s[2], s[1])
    return np.round(s).astype(int)


def affine_yx(arr, angle_deg, scale, order=1, mode="constant", centre=None):
    """Rotate by ``angle_deg`` and zoom by ``scale`` in YX about ``centre`` (ZYX voxels,"""
    from scipy.ndimage import affine_transform

    a = np.deg2rad(float(angle_deg))
    (c, s) = (np.cos(a), np.sin(a))
    m = np.eye(3)
    m[1:, 1:] = np.array([[c, -s], [s, c]]) / float(scale)
    m = np.round(m, 12)
    centre = (
        (np.asarray(arr.shape[1:], dtype=np.float64) - 1.0) / 2.0
        if centre is None
        else np.asarray(centre, dtype=np.float64)
    )
    offset = centre - m @ centre
    out = np.empty_like(arr)
    for ch in range(arr.shape[0]):
        out[ch] = affine_transform(arr[ch], m, offset=offset, order=order, mode=mode)
    return out


def gamma_intensity(x, gamma):
    """nnU-Net gamma: rescale ``x`` to [0, 1] jointly over all frames, raise to ``gamma``,"""
    (lo, hi) = (float(x.min()), float(x.max()))
    if hi - lo < 1e-06:
        return x
    return (((x - lo) / (hi - lo)) ** float(gamma) * (hi - lo) + lo).astype(np.float32)


def blur_yx(x, sigma):
    """Gaussian blur of ``(C, Z, Y, X)`` in YX only."""
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(x, sigma=(0.0, 0.0, float(sigma), float(sigma))).astype(np.float32)


def lowres_yx(x, factor):
    """Simulate a coarser YX sampling: nearest down to ``factor`` of the size, bilinear back."""
    (c, z, h, w) = x.shape
    t = torch.from_numpy(np.ascontiguousarray(x)).reshape(c * z, 1, h, w)
    small = (max(1, round(h * float(factor))), max(1, round(w * float(factor))))
    t = F.interpolate(t, size=small, mode="nearest")
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return t.reshape(c, z, h, w).numpy()


class PrecutCropDataset(torch.utils.data.Dataset):
    """Crops already cut by ``cut_crops``. Jitter re-slices inside the margin."""

    def __init__(
        self,
        crops,
        items,
        crop_size=CROP_SIZE,
        margin=(0, 0, 0),
        aug=False,
        rng=None,
        rot90=False,
        radius_um=1.625,
        gaussian_jitter=(0, 0, 0),
        intensity_noise=0.0,
        n_intensity=None,
        stride_multi_prob=0.0,
        stride_multi_max_offset=3,
        stride_multi_interphase_only=False,
        stride_multi_interphase_prev_max_offset=None,
        stride_multi_interphase_next_max_offset=None,
        stride_multi_mother_prev_max_offset=None,
        stride_multi_mother_next_max_offset=None,
        stride_multi_daughter_prev_max_offset=None,
        stride_multi_daughter_next_max_offset=None,
        xy_pool=1,
        continuation_margin=None,
        teacher_supervised=False,
        stride_cls=False,
        affine_prob=0.0,
        rotate_deg=45.0,
        scale_range=(0.85, 1.15),
        gamma_prob=0.0,
        gamma_range=(0.7, 1.5),
        blur_prob=0.0,
        blur_sigma=(0.5, 1.0),
        lowres_prob=0.0,
        lowres_range=(0.5, 1.0),
        teacher_aug=False,
    ):
        self.crops = crops
        self.items = list(items)
        if n_intensity is not None:
            self.n_intensity = int(n_intensity)
        else:
            self.n_intensity = 3 if int(crops.shape[1]) >= 3 else 1
        self.crop_size = tuple(int(s) for s in crop_size)
        self.margin = tuple(int(m) for m in margin)
        self.aug = bool(aug)
        self.rot90 = bool(rot90)
        self.radius_um = float(radius_um)
        self.gaussian_jitter = tuple(float(j) for j in gaussian_jitter)
        self.intensity_noise = float(intensity_noise)
        self.stride_multi_prob = float(stride_multi_prob) if aug else 0.0
        self.stride_multi_max_offset = int(stride_multi_max_offset)
        shared = self.stride_multi_max_offset
        self.stride_multi_role_offsets = {
            0: (
                int(stride_multi_interphase_prev_max_offset or shared),
                int(stride_multi_interphase_next_max_offset or shared),
            ),
            1: (int(stride_multi_mother_prev_max_offset or shared), int(stride_multi_mother_next_max_offset or shared)),
            2: (
                int(stride_multi_daughter_prev_max_offset or shared),
                int(stride_multi_daughter_next_max_offset or shared),
            ),
        }
        if any(k < 1 or k > 3 for pair in self.stride_multi_role_offsets.values() for k in pair):
            raise ValueError("role-specific stride multi offsets must be between 1 and 3")
        self.stride_multi_interphase_only = bool(stride_multi_interphase_only) and self.stride_multi_prob > 0
        self.xy_pool = int(xy_pool)
        self.teacher_supervised = bool(teacher_supervised) and bool(aug)
        self.stride_cls = bool(stride_cls)
        self.teacher_views = False or False or self.teacher_supervised
        self.multi_query = 0.0 > 0 or self.teacher_views
        self.continuation_margin = (
            None if continuation_margin is None else np.asarray(continuation_margin, dtype=np.float64).reshape(3)
        )
        self.affine_prob = float(affine_prob) if aug else 0.0
        self.rotate_deg = float(rotate_deg)
        self.scale_range = tuple(float(s) for s in scale_range)
        self.gamma_prob = float(gamma_prob) if aug else 0.0
        self.gamma_range = tuple(float(s) for s in gamma_range)
        self.blur_prob = float(blur_prob) if aug else 0.0
        self.blur_sigma = tuple(float(s) for s in blur_sigma)
        self.lowres_prob = float(lowres_prob) if aug else 0.0
        self.lowres_range = tuple(float(s) for s in lowres_range)
        self.teacher_aug = bool(teacher_aug) and self.teacher_supervised
        if self.affine_prob > 0 and self.xy_pool != 1:
            raise ValueError("affine augmentation needs xy_pool=1 (maps and crop share a grid)")
        self.rng = rng if rng is not None else np.random.default_rng()

    def __len__(self):
        return len(self.items)

    def _slice(self):
        off = []
        for m in self.margin:
            off.append(int(self.rng.integers(0, 2 * m + 1)) if self.aug and m else m)
        return (tuple(slice(o, o + c) for (o, c) in zip(off, self.crop_size)), off)

    def _get_raw(self, i):
        return (self.crops[i], self.items[i])

    def _query_centre(self, off):
        """Crop-grid position of the item's query for jitter offset ``off``."""
        (gz, gy, gx) = pooled_gaussian_centre(self.crop_size, self.xy_pool)
        (mz, my, mx) = self.margin
        return np.asarray((gz + mz - off[0], gy + my - off[1], gx + mx - off[2]), dtype=np.float64)

    def _native_to_crop(self, item, off, pts):
        """Crop-grid positions of native ``pts`` for the crop cut around ``item``."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        d = (pts - np.round(np.asarray(item["zyx"], dtype=np.float64))) / np.asarray((1.0, self.xy_pool, self.xy_pool))
        return self._query_centre(off) + d

    def _cut_frames(self, item, off):
        """Indices into ``item_sphere_maps``' frame mask whose GT target is cut by the crop"""
        frames = [(0, as_zyx_list(item.get("prev_zyx"))), (2, as_zyx_list(item.get("next_zyx")))]
        if int(item.get("y", 0)) == 2:
            frames.append((3, as_zyx_list(item.get("t_extra_zyx"))))
        lo = self.continuation_margin / np.asarray((1.0, self.xy_pool, self.xy_pool))
        hi = np.asarray(self.crop_size, dtype=np.float64) - 1.0 - lo
        cut = []
        for f, pts in frames:
            if pts:
                pos = self._native_to_crop(item, off, pts)
                if not np.all((pos >= lo) & (pos <= hi)):
                    cut.append(f)
        return cut

    def _guard_radius(self, item):
        """Per-axis jitter radius ``r`` such that every offset in ``margin +- r`` keeps all"""
        pts = as_zyx_list(item.get("prev_zyx")) + as_zyx_list(item.get("next_zyx"))
        if int(item.get("y", 0)) == 2:
            pts += as_zyx_list(item.get("t_extra_zyx"))
        m = np.asarray(self.margin, dtype=np.float64)
        if not pts:
            return m.astype(int)
        pos = self._native_to_crop(item, m, pts)
        lo = self.continuation_margin / np.asarray((1.0, self.xy_pool, self.xy_pool))
        hi = np.asarray(self.crop_size, dtype=np.float64) - 1.0 - lo
        if np.any(pos < lo) or np.any(pos > hi):
            return None
        r = np.minimum((pos - lo).min(axis=0), (hi - pos).min(axis=0))
        return np.minimum(np.floor(r), m).astype(int)

    def continuation_reach_stats(self):
        """``{"items", "tight", "unfit"}`` for the plain (stride-1) view of every item:"""
        m = np.asarray(self.margin)
        tight = unfit = 0
        for it in self.items:
            r = self._guard_radius(it)
            unfit += r is None
            tight += r is None or bool(np.any(r < m))
        return {"items": len(self.items), "tight": tight, "unfit": unfit}

    def _gaussian(self, centre):
        """Query channel at crop-grid ``centre``, with the training jitter/radius draws."""
        (cz, cy, cx) = (float(c) for c in centre)
        if self.aug and any(self.gaussian_jitter):
            (jz, jy, jx) = self.gaussian_jitter
            if jz > 0:
                cz += float(self.rng.uniform(-jz, jz))
            if jy > 0:
                cy += float(self.rng.uniform(-jy, jy))
            if jx > 0:
                cx += float(self.rng.uniform(-jx, jx))
        r_um = self.radius_um
        return make_gaussian_channel(
            self.crop_size, (cz, cy, cx), radius_um=r_um, scale_um=pooled_scale_um(self.xy_pool)
        )

    def __getitem__(self, i):
        (slices, off) = self._slice()
        (crop_raw, item) = self._get_raw(i)
        cls_w = 1.0
        if self.stride_multi_prob > 0:
            from cell_tracking.soon.candidates import stride_view_multi

            half = crop_raw.shape[0] // 2
            eligible = not self.stride_multi_interphase_only or int(item.get("y", -1)) == 0
            view = None
            prev_k = next_k = 1
            if eligible and self.rng.random() < self.stride_multi_prob:
                (prev_m, next_m) = self.stride_multi_role_offsets.get(
                    int(item.get("y", 0)), (self.stride_multi_max_offset,) * 2
                )
                prev_k = int(self.rng.integers(1, prev_m + 1))
                next_k = int(self.rng.integers(1, next_m + 1))
                if prev_k == 1 and next_k == 1:
                    if self.rng.random() < 0.5:
                        if prev_m >= 2:
                            prev_k = int(self.rng.integers(2, prev_m + 1))
                        elif next_m >= 2:
                            next_k = int(self.rng.integers(2, next_m + 1))
                    elif next_m >= 2:
                        next_k = int(self.rng.integers(2, next_m + 1))
                    elif prev_m >= 2:
                        prev_k = int(self.rng.integers(2, prev_m + 1))
                if prev_k == 1 and next_k == 1:
                    view = None
                else:
                    view = stride_view_multi(item, prev_k, next_k)
                if view is not None and self.stride_multi_interphase_only:
                    if any(len(view.get(k) or []) > 1 for k in ("prev_zyx", "next_zyx")):
                        view = None
            if view is not None:
                (item, cls_w) = (view, 1.0 if self.stride_cls else 0.0)
                crop_raw = crop_raw[[half - prev_k, half, half + next_k]]
            else:
                crop_raw = crop_raw[[half - 1, half, half + 1]]
        cut_frames = []
        if self.aug and self.continuation_margin is not None:
            r = self._guard_radius(item)
            if r is None:
                off = list(self.margin)
                cut_frames = self._cut_frames(item, off)
            elif np.any(r < np.asarray(self.margin)):
                off = [m + int(self.rng.integers(-k, k + 1)) if k else m for (m, k) in zip(self.margin, r, strict=True)]
            slices = tuple(slice(o, o + c) for (o, c) in zip(off, self.crop_size, strict=True))
        y = float(item["y"])
        P = self.xy_pool
        native_pad = native_crop_size(crop_raw.shape[1:], P)
        off_native = (int(off[0]), int(off[1]) * P, int(off[2]) * P)
        spheres = None
        frame_mask = None
        aff = self._draw_affine()
        if aff is not None:
            (crop, spheres, frame_mask) = self._affine_window(crop_raw, item, native_pad, off, aff)
        else:
            from cell_tracking.soon.targets import item_sphere_maps

            (spheres, frame_mask) = item_sphere_maps(
                item,
                native_pad,
                radius_um=self.radius_um,
                soft=True,
                split_sisters=True,
                window=(off_native, native_crop_size(self.crop_size, P)),
            )
            crop = crop_raw[:, slices[0], slices[1], slices[2]].astype(np.float32)
        if frame_mask is not None and cut_frames:
            frame_mask = frame_mask.copy()
            frame_mask[cut_frames] = 0.0
        g = None
        nbrs = np.zeros((0, 6))
        g = self._gaussian(self._query_centre(off))
        if aff is not None:
            g = affine_yx(g, *aff)
        flips = [False, False, False]
        rot_k = 0
        if self.aug:
            arrs = [crop, g, spheres]
            for a in range(3):
                if self.rng.random() < 0.5:
                    arrs = [None if v is None else np.flip(v, axis=a + 1) for v in arrs]
                    flips[a] = True
            if self.rot90 and crop.shape[2] == crop.shape[3]:
                rot_k = int(self.rng.integers(0, 4))
                if rot_k:
                    arrs = [None if v is None else np.rot90(v, rot_k, axes=(2, 3)) for v in arrs]
            (crop, g, spheres) = (None if v is None else np.ascontiguousarray(v) for v in arrs)
            self._photometric(crop, min(self.n_intensity, crop.shape[0]))
        if self.multi_query:
            teachers = (
                self._teacher_views(crop_raw, nbrs, off=off, flips=flips, rot_k=rot_k, item=item, native_pad=native_pad)
                if self.teacher_views and cls_w > 0
                else []
            )
            return self._multi_query_samples(crop, g, spheres, frame_mask, item, y, cls_w, nbrs, teachers)
        if g is not None:
            crop = np.concatenate([crop, g], axis=0)
        x = torch.from_numpy(np.ascontiguousarray(crop, dtype=np.float32))
        y_t = torch.tensor(y, dtype=torch.float32)
        from cell_tracking.soon.targets import downsample_yx_max, item_is_noisy_source, remask_empty_frames

        spheres = downsample_yx_max(spheres)
        frame_mask = remask_empty_frames(spheres, frame_mask)
        from cell_tracking.soon.targets import route_class_aware

        (spheres, frame_mask) = route_class_aware(
            spheres, frame_mask, y, next_div=self._next_div(item), ignore_premitotic_next_b=False
        )
        noisy = torch.tensor(1.0 if item_is_noisy_source(item) else 0.0, dtype=torch.float32)
        out = (
            x,
            y_t,
            torch.from_numpy(np.ascontiguousarray(spheres, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(frame_mask, dtype=np.float32)),
            noisy,
        )
        if 0.0 > 0 or self.stride_multi_prob > 0:
            out = out + (torch.tensor(cls_w, dtype=torch.float32),)
        return out

    def _next_div(self, item):
        """False when ``--next-b-daughters-only`` and the item's t+1 successor is one cell."""
        if not True or item is None:
            return True
        return len(item.get("next_zyx") or []) >= 2

    def _affine_window(self, crop_raw, item, native_pad, off, aff):
        cs = np.asarray(self.crop_size, dtype=np.float64)
        centre = np.asarray(off, dtype=np.float64) + (cs - 1.0) / 2.0
        sl = tuple(slice(int(o), int(o) + int(c)) for (o, c) in zip(off, self.crop_size, strict=True))
        full = affine_yx(np.asarray(crop_raw, dtype=np.float32), *aff, mode="nearest", centre=centre)
        crop = np.ascontiguousarray(full[:, sl[0], sl[1], sl[2]])
        from cell_tracking.soon.targets import item_sphere_maps

        (sph, mask) = item_sphere_maps(item, native_pad, radius_um=self.radius_um, soft=True, split_sisters=True)
        sph = affine_yx(sph, *aff, centre=centre)[:, sl[0], sl[1], sl[2]]
        return (crop, np.ascontiguousarray(sph), mask)

    def _draw_affine(self):
        """``(angle_deg, scale)`` with probability ``affine_prob``, else None."""
        if self.affine_prob > 0 and self.rng.random() < self.affine_prob:
            return (
                float(self.rng.uniform(-self.rotate_deg, self.rotate_deg)),
                float(self.rng.uniform(*self.scale_range)),
            )
        return None

    def _photometric(self, crop, n_int):
        """In place on ``crop[:n_int]``: blur, gain/bias, low resolution, gamma, noise."""
        if self.blur_prob > 0 and self.rng.random() < self.blur_prob:
            crop[:n_int] = blur_yx(crop[:n_int], self.rng.uniform(*self.blur_sigma))
        crop[:n_int] = crop[:n_int] * np.float32(self.rng.uniform(0.8, 1.2)) + np.float32(self.rng.uniform(-0.1, 0.1))
        if self.lowres_prob > 0 and self.rng.random() < self.lowres_prob:
            crop[:n_int] = lowres_yx(crop[:n_int], self.rng.uniform(*self.lowres_range))
        if self.gamma_prob > 0 and self.rng.random() < self.gamma_prob:
            crop[:n_int] = gamma_intensity(crop[:n_int], self.rng.uniform(*self.gamma_range))
        if self.intensity_noise > 0:
            noise = np.float32(self.rng.normal(0.0, self.intensity_noise, size=crop[:n_int].shape))
            crop[:n_int] = crop[:n_int] + noise

    def _teacher_views(
        self, crop_raw, nbrs, off=None, flips=(False, False, False), rot_k=0, item=None, native_pad=None
    ):
        """``[(query index, (C+1, Z, Y, X) centred crop + Gaussian[, aux shift]), ...]`` for"""
        P = self.xy_pool
        d_all = np.zeros((1 + len(nbrs), 3))
        if len(nbrs):
            d_all[1:] = nbrs[:, :3] / np.asarray((1.0, P, P))
        m = np.asarray(self.margin, dtype=np.float64)
        out = []
        for k, d in enumerate(d_all):
            o = m + np.round(d)
            if False or self.teacher_supervised:
                o = teacher_origin_even(o, off, m)
                if o is None:
                    continue
            if np.any(o < 0) or np.any(o > 2 * m):
                continue
            sl = tuple(slice(int(a), int(a) + c) for (a, c) in zip(o, self.crop_size, strict=True))
            centre = self._query_centre(o) + d
            g = make_gaussian_channel(self.crop_size, centre, radius_um=self.radius_um, scale_um=pooled_scale_um(P))
            supervised = self.teacher_supervised and k == 0 and (item is not None)
            aff = self._draw_affine() if supervised and self.teacher_aug else None
            pre = None
            if aff is not None:
                (intens, sph, tmask) = self._affine_window(crop_raw, item, native_pad, o, aff)
                pre = (sph, tmask)
                view = np.concatenate([intens, affine_yx(g, *aff)], axis=0)
            else:
                view = np.concatenate([crop_raw[:, sl[0], sl[1], sl[2]], g], axis=0)
            if not (False or self.teacher_supervised):
                out.append((k, view))
                continue
            view = augment_view(view, flips, rot_k)
            shift = aug_shift(np.asarray(o, float) - np.asarray(off, float), flips, rot_k)
            targets = None
            if supervised:
                targets = self._teacher_targets(item, native_pad, o, flips, rot_k, pre=pre)
                if self.teacher_aug:
                    view = view.astype(np.float32, copy=True)
                    self._photometric(view, min(self.n_intensity, view.shape[0] - 1))
            out.append((k, view, (int(shift[0]), int(shift[1]) // 2, int(shift[2]) // 2), targets))
        return out

    def _teacher_targets(self, item, native_pad, o, flips, rot_k, pre=None):
        from cell_tracking.soon.targets import item_sphere_maps

        P = self.xy_pool
        if pre is not None:
            (sph, mask) = pre
        else:
            o_native = (int(o[0]), int(o[1]) * P, int(o[2]) * P)
            (sph, mask) = item_sphere_maps(
                item,
                native_pad,
                radius_um=self.radius_um,
                soft=True,
                split_sisters=True,
                window=(o_native, native_crop_size(self.crop_size, P)),
            )
        if self.continuation_margin is not None:
            cut = self._cut_frames(item, o)
            if cut:
                mask = mask.copy()
                mask[cut] = 0.0
        return (augment_view(sph, flips, rot_k), mask)

    def _multi_query_samples(self, crop, g, spheres, frame_mask, item, y, cls_w, nbrs, teachers=()):
        """``[(x, y, spheres, frame_mask, noisy, cls_w, cls_eps[, cons_rel]), ...]``: the GT"""
        from cell_tracking.soon.targets import (
            downsample_yx_max,
            item_is_noisy_source,
            remask_empty_frames,
            route_class_aware,
        )
        from cell_tracking.soon.multiquery import GLOBAL_EPS

        spheres = downsample_yx_max(spheres)
        frame_mask = remask_empty_frames(spheres, frame_mask)
        noisy = torch.tensor(1.0 if item_is_noisy_source(item) else 0.0, dtype=torch.float32)
        queries = [(y, 1.0, float(cls_w), GLOBAL_EPS)] + [(float(r[3]), 0.0, float(r[4]), float(r[5])) for r in nbrs]
        out = []
        for k, (yk, aux_on, wk, ek) in enumerate(queries):
            xk = np.concatenate([crop, g[k : k + 1]], axis=0)
            (sk, mk) = (spheres, frame_mask)
            (sk, mk) = route_class_aware(
                spheres,
                frame_mask,
                yk,
                next_div=self._next_div(item) if k == 0 else True,
                ignore_premitotic_next_b=False,
            )
            mk = np.asarray(mk, dtype=np.float32) * np.float32(aux_on)
            out.append(
                (
                    torch.from_numpy(np.ascontiguousarray(xk, dtype=np.float32)),
                    torch.tensor(yk, dtype=torch.float32),
                    torch.from_numpy(np.ascontiguousarray(sk, dtype=np.float32)),
                    torch.from_numpy(np.ascontiguousarray(mk, dtype=np.float32)),
                    noisy,
                    torch.tensor(wk, dtype=torch.float32),
                    torch.tensor(ek, dtype=torch.float32),
                )
            )
        if not self.teacher_views:
            return out
        rel = [0] * len(out)
        n = len(out)
        for j, t in enumerate(teachers):
            rel[t[0]] = n + j - t[0]
        for t in teachers:
            (k, view) = (t[0], t[1])
            s = out[k]
            tgt = t[3] if len(t) > 3 else None
            (tsph, tmask) = (s[2], torch.zeros_like(s[3]))
            teacher_cls_w = 0.0
            if tgt is not None:
                tsph = downsample_yx_max(tgt[0])
                tmask = remask_empty_frames(tsph, tgt[1])
                (tsph, tmask) = route_class_aware(
                    tsph,
                    tmask,
                    queries[k][0],
                    next_div=self._next_div(item) if k == 0 else True,
                    ignore_premitotic_next_b=False,
                )
                tsph = torch.from_numpy(np.ascontiguousarray(tsph, dtype=np.float32))
                tmask = torch.from_numpy(np.ascontiguousarray(tmask, dtype=np.float32))
                teacher_cls_w = float(queries[k][2])
            row = (
                torch.from_numpy(np.ascontiguousarray(view, dtype=np.float32)),
                s[1],
                tsph,
                tmask,
                s[4],
                torch.tensor(teacher_cls_w),
                s[6],
            )
            out.append(row)
        return out


class BalancedEpochSampler(torch.utils.data.Sampler):
    """Class-balanced epochs of a FIXED length over an arbitrarily large negative pool."""

    def __init__(self, labels, n_samples, seed=0, neg_label=0, sampler_labels=None, slot_weights=None):
        self.labels = np.asarray(labels if sampler_labels is None else sampler_labels, dtype=np.int64)
        self.n_samples = int(n_samples)
        self.neg_label = int(neg_label)
        self.classes = sorted(int(c) for c in np.unique(self.labels))
        if self.n_samples < len(self.classes):
            raise ValueError(f"n_samples {n_samples} < number of classes {len(self.classes)}")
        self.idx = {c: np.flatnonzero(self.labels == c) for c in self.classes}
        self.rng = np.random.default_rng(seed)
        self._neg_perm = (
            self.rng.permutation(self.idx[self.neg_label]) if self.neg_label in self.idx else np.zeros(0, np.int64)
        )
        self._neg_cursor = 0
        self.per_class = self.n_samples // len(self.classes)
        if slot_weights is None:
            self.counts = {c: self.per_class for c in self.classes}
        else:
            missing = [c for c in self.classes if c not in slot_weights]
            if missing:
                raise ValueError(f"slot_weights has no weight for slots {missing}")
            total = float(sum(float(slot_weights[c]) for c in self.classes))
            self.counts = {c: max(1, int(self.n_samples * float(slot_weights[c]) / total)) for c in self.classes}

    def _take_negatives(self, n):
        out = []
        while n > 0:
            if self._neg_cursor >= len(self._neg_perm):
                self._neg_perm = self.rng.permutation(self.idx[self.neg_label])
                self._neg_cursor = 0
            k = min(n, len(self._neg_perm) - self._neg_cursor)
            out.append(self._neg_perm[self._neg_cursor : self._neg_cursor + k])
            self._neg_cursor += k
            n -= k
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def __iter__(self):
        parts = []
        for c in self.classes:
            if c == self.neg_label and len(self.idx[c]):
                parts.append(self._take_negatives(self.counts[c]))
            else:
                parts.append(self.rng.choice(self.idx[c], size=self.counts[c], replace=True))
        order = np.concatenate(parts)
        self.rng.shuffle(order)
        return iter(int(i) for i in order)

    def __len__(self):
        return int(sum(self.counts.values()))


def mix_counts(n_samples, class_mix):
    """Per-class draws for one epoch: ``n_samples`` split by ``class_mix`` ({class: weight}),"""
    classes = sorted(class_mix)
    w = np.asarray([float(class_mix[c]) for c in classes])
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError(f"class_mix needs non-negative weights with a positive sum: {class_mix}")
    raw = w / w.sum() * int(n_samples)
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: int(n_samples) - int(counts.sum())]:
        counts[i] += 1
    return {c: int(k) for (c, k) in zip(classes, counts, strict=True)}


class EpochSamplerV2(torch.utils.data.Sampler):
    """``--sampler v2``: every epoch is exactly ``n_samples`` draws split by ``class_mix``."""

    def __init__(self, labels, n_samples, class_mix, seed=0, neg_label=0, stream_negatives=False):
        self.n_samples = int(n_samples)
        self.class_mix = {int(c): float(w) for (c, w) in class_mix.items()}
        self.neg_label = int(neg_label)
        self.stream_negatives = bool(stream_negatives)
        self.rng = np.random.default_rng(seed)
        self.counts = mix_counts(self.n_samples, self.class_mix)
        (self._perm, self._cursor) = ({}, {})
        self.idx = {}
        self.set_labels(labels)

    def set_labels(self, labels):
        labels = np.asarray(labels, dtype=np.int64)
        extra = sorted(set(np.unique(labels).tolist()) - set(self.class_mix))
        if extra:
            raise ValueError(f"labels {extra} have no class_mix weight")
        new = {c: np.flatnonzero(labels == c) for c in self.class_mix}
        for c, ix in new.items():
            if self.counts[c] > 0 and len(ix) == 0:
                raise ValueError(f"class {c} has weight but no items")
            stream_neg = self.stream_negatives and c == self.neg_label
            if stream_neg:
                if self.counts[c] > 0 and len(ix) == 0:
                    raise ValueError("stream shard holds no negatives")
                (self._perm[c], self._cursor[c]) = (self.rng.permutation(ix), 0)
            elif c in self.idx and (not np.array_equal(self.idx[c], ix)):
                raise ValueError(f"class {c} rows changed between epochs")
        self.idx = new

    def _take(self, c, n):
        out = []
        while n > 0:
            if c not in self._perm or self._cursor[c] >= len(self._perm[c]):
                (self._perm[c], self._cursor[c]) = (self.rng.permutation(self.idx[c]), 0)
            k = min(n, len(self._perm[c]) - self._cursor[c])
            out.append(self._perm[c][self._cursor[c] : self._cursor[c] + k])
            self._cursor[c] += k
            n -= k
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def __iter__(self):
        order = np.concatenate([self._take(c, k) for (c, k) in self.counts.items()])
        self.rng.shuffle(order)
        return iter(int(i) for i in order)

    def __len__(self):
        return self.n_samples


def reseed_worker(_worker_id):
    """DataLoader ``worker_init_fn``: a forked worker inherits the dataset's numpy ``rng``"""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)


class _Rows:
    """Row-indexable view of two crop arrays stacked along axis 0, without copying."""

    def __init__(self, head, tail):
        (self.head, self.tail) = (head, tail)
        self.shape = (len(head) + len(tail), *head.shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        n = len(self.head)
        return self.head[i] if i < n else self.tail[i - n]


class NegativeStream:
    """Train crops for a negative pool larger than RAM."""

    def __init__(self, items, cut, shard, seed=0, depth=1):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        self.cut = cut
        self.pos = [r for r in items if int(r["y"]) != 0 or r.get("hard_neg")]
        self.neg = [r for r in items if int(r["y"]) == 0 and (not r.get("hard_neg"))]
        self.shard = max(1, min(int(shard), len(self.neg)))
        self.rng = np.random.default_rng(seed)
        (self._order, self._cursor) = (np.zeros(0, np.int64), 0)
        self.pos_crops = cut(self.pos)
        self.depth = max(1, int(depth))
        self._pool = ThreadPoolExecutor(max_workers=self.depth)
        self._queue = deque(self._pool.submit(self._cut_shard, self._draw()) for _ in range(self.depth))

    def _draw(self):
        picked = []
        while len(picked) < self.shard:
            if self._cursor >= len(self._order):
                (self._order, self._cursor) = (self.rng.permutation(len(self.neg)), 0)
            k = min(self.shard - len(picked), len(self._order) - self._cursor)
            picked.extend(self.neg[i] for i in self._order[self._cursor : self._cursor + k])
            self._cursor += k
        return picked

    def _cut_shard(self, items):
        import time

        t0 = time.perf_counter()
        return (items, self.cut(items), time.perf_counter() - t0)

    def swap_into(self, ds, prefetch=True):
        """Point ``ds`` (a :class:`PrecutCropDataset`) at the next shard -- rows are the"""
        import time

        t0 = time.perf_counter()
        (neg, neg_crops, cut_s) = self._queue.popleft().result()
        (ds.crops, ds.items) = (_Rows(self.pos_crops, neg_crops), self.pos + neg)
        if prefetch:
            self._queue.append(self._pool.submit(self._cut_shard, self._draw()))
        return (cut_s, time.perf_counter() - t0)


def decode_native_masks(fsm, vol, device="cpu", frame_at=None):
    """Native-res instance map from a UnetCellPose detector (pooled decode + unpool)."""
    from cell_tracking.detector.inference import decode_instances
    from cell_tracking.common.io import set_pool, unpool_labels

    set_pool(fsm.pool)
    inst = decode_instances(fsm, vol, device=device, frame_at=frame_at)
    return unpool_labels(inst, vol.shape, f=fsm.pool)
