import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from cell_tracking.common import config
from cell_tracking.common.config import BG_LABEL, input_offsets
from cell_tracking.common.io import (
    get_pool,
    load_seg,
    load_volume,
    normalize,
    pool_labels,
    pool_xy,
    seg_file,
    seg_paths,
    seg_stats,
)
from cell_tracking.detector.targets import (
    confident_background,
    foreground_valid_mask,
    masks_to_flows_3d,
    split_bg,
    time_to_division,
    track_flow,
)
from cell_tracking.detector.augment import augment_geom, augment_photo
from cell_tracking.detector.data_utils import _LRU

REPO_ROOT = Path.cwd()


def _default_frame_cache_dir(seg_dir: str) -> Path:
    """Stable on-disk pooled-frame cache path for (seg_dir, POOL)."""
    key = hashlib.sha1(f"{os.path.realpath(seg_dir)}|p{get_pool()}".encode()).hexdigest()[:12]
    return REPO_ROOT / "cache" / "unetcellpose_pooled" / f"{key}_p{get_pool()}"


def _neg_cache_component(data_dir: str, dilate: int, otsu_classes: int, dilate_map: dict | None = None) -> str:
    """Directory name identifying everything `confident_background` reads."""
    dmap = ""
    if dilate_map:
        dmap = "|" + ",".join((f"{k}:{v}" for k, v in sorted(dilate_map.items())))
    key = hashlib.sha1(
        f"{os.path.realpath(data_dir)}|p{get_pool()}|d{dilate}|o{otsu_classes}|s{config.OTSU_SCALE}|m{config.BG_MIN_VOX}|b{config.BG_BORDER_ONLY}{dmap}".encode()
    ).hexdigest()[:12]
    tag = f"{key}_p{get_pool()}_d{dilate}_o{otsu_classes}"
    return tag + ("_dmap" if dilate_map else "")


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


class _ImgStore:
    """Dict-like image view: membership = planned intensity keys; values load lazily."""

    __slots__ = ("_ds",)

    def __init__(self, ds: "SegFlowDataset"):
        self._ds = ds

    def __contains__(self, key):
        return key in self._ds._img_keys and key not in self._ds._img_missing

    def __getitem__(self, key):
        img = self._ds._load_img(key, required=True)
        if img is None:
            raise KeyError(key)
        return img

    def get(self, key, default=None):
        if key not in self._ds._img_keys:
            return default
        img = self._ds._load_img(key, required=False)
        return default if img is None else img

    def __iter__(self):
        return (k for k in self._ds._img_keys if k not in self._ds._img_missing)

    def __len__(self):
        return sum(1 for _ in self)


class _LblStore:
    """Dict-like label view: membership = seg_*.npy on disk for a planned label key."""

    __slots__ = ("_ds",)

    def __init__(self, ds: "SegFlowDataset"):
        self._ds = ds

    def __contains__(self, key):
        return key in self._ds._lbl_keys

    def __getitem__(self, key):
        if key not in self._ds._lbl_keys:
            raise KeyError(key)
        return self._ds._load_lbl(key)

    def get(self, key, default=None):
        if key not in self._ds._lbl_keys:
            return default
        return self._ds._load_lbl(key)

    def __iter__(self):
        return iter(self._ds._lbl_keys)

    def __len__(self):
        return len(self._ds._lbl_keys)


def discover_movies(seg_dir, data_dir):
    """{name: [t, ...]} for every seg_<name>_t{t}.{npy,npz} whose {name}.zarr exists."""
    import collections

    movies = collections.defaultdict(list)
    skipped = 0
    for p, name, t in seg_paths(seg_dir):
        if not os.path.isdir(os.path.join(data_dir, name + ".zarr")):
            continue
        if seg_stats(p)[0] == 0:
            skipped += 1
            continue
        movies[name].append(int(t))
    if skipped:
        print(f"discover_movies: skipped {skipped} empty-annotation frame(s)", flush=True)
    return {k: sorted(v) for k, v in movies.items()}


def is_div(flag) -> bool:
    """True for both the legacy string "div" and the {"type":"div", ...} object form."""
    return flag == "div" or (isinstance(flag, dict) and flag.get("type") == "div")


def read_flags(seg_dir, name, t) -> dict:
    """{int track_id: flag} from seg_<name>_t{t}.flags.json; {} if absent or unreadable."""
    p = os.path.join(seg_dir, f"seg_{name}_t{t}.flags.json")
    try:
        with open(p) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        print(f"read_flags: {p} root is not a JSON object, ignoring", flush=True)
        return {}
    out = {}
    for k, v in raw.items():
        try:
            out[int(k)] = v
        except (TypeError, ValueError):
            print(f"read_flags: {p} has non-integer key {k!r}, dropping", flush=True)
    return out


def div_children(flags) -> dict:
    """{parent_id: (child_a, child_b)} for div flags that carry an explicit children pair."""
    out = {}
    for pid, fl in flags.items():
        if isinstance(fl, dict) and fl.get("type") == "div":
            ch = fl.get("children") or []
            if len(ch) == 2:
                try:
                    out[int(pid)] = (int(ch[0]), int(ch[1]))
                except (TypeError, ValueError):
                    continue
    return out


class SegFlowDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        seg_dir,
        data_dir,
        samples,
        train,
        aug=None,
        seed=3,
        ignore_radius_um=6.0,
        ttd_window=4,
        cache_frames=128,
        frame_cache_dir=False,
        neg_cache_dir=False,
        ttd_targets=True,
    ):
        self.seg_dir = seg_dir
        self.data_dir = data_dir
        self.samples = samples
        self.train = train
        self.aug = aug or {}
        self.patch = None
        self.ignore_radius_um = ignore_radius_um
        self.bg_dilate = None
        self.otsu_classes = None
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self._seeded = False
        self.horizons = int(0)
        self.context = int(0)
        self.in_offsets = input_offsets(0, 0)
        self._ctx_offsets = tuple(o for o in (0,) if o != 0)
        self.ttd_window = int(ttd_window)
        self.ttd_targets = bool(ttd_targets)
        self._soon_tables_injected = None is not None
        self._sample_set = {tuple(s) for s in samples}
        self.cache_frames = int(cache_frames)
        if frame_cache_dir is False or frame_cache_dir == "":
            self.frame_cache_dir = None
        elif frame_cache_dir is True or frame_cache_dir is None:
            self.frame_cache_dir = _default_frame_cache_dir(seg_dir)
        else:
            self.frame_cache_dir = Path(frame_cache_dir)
        self._bg_dilate_map = {}
        self._bg_dilate_eff = int(config.BG_DILATE)
        self._otsu_classes_eff = int(config.OTSU_CLASSES)
        if neg_cache_dir is False or neg_cache_dir == "":
            self.neg_cache_dir = None
        else:
            comp = _neg_cache_component(
                data_dir, self._bg_dilate_eff, self._otsu_classes_eff, dilate_map=self._bg_dilate_map
            )
            root = (
                REPO_ROOT / "cache" / "unetcellpose_negbg"
                if neg_cache_dir is True or neg_cache_dir is None
                else Path(neg_cache_dir)
            )
            self.neg_cache_dir = root / comp
        self._img_lru = _LRU(self.cache_frames)
        self._lbl_lru = _LRU(self.cache_frames)
        self._flow_cache = _LRU(self.cache_frames)
        self._neg_cache = _LRU(self.cache_frames)
        self._flags = {}
        self._img_keys = set()
        self._lbl_keys = set()
        self._img_missing = set()
        self._img = _ImgStore(self)
        self._lbl = _LblStore(self)
        self._build_lineage(seg_dir, data_dir)
        img_offsets = set((0,)) | set(range(0, 0 + 1))
        lbl_offsets = img_offsets
        self._img_offsets = frozenset(img_offsets)
        self._lbl_offsets = frozenset(lbl_offsets)
        for name, t in samples:
            for k in sorted(img_offsets):
                if t + k < 0:
                    continue
                key = (name, t + k)
                self._img_keys.add(key)
                if seg_file(seg_dir, name, t + k) is not None:
                    self._lbl_keys.add(key)
            for k in sorted(lbl_offsets - img_offsets):
                if t + k < 0:
                    continue
                key = (name, t + k)
                if seg_file(seg_dir, name, t + k) is not None:
                    self._lbl_keys.add(key)

    def __len__(self):
        return len(self.samples)

    def _cache_path(self, kind: str, key) -> Path | None:
        if self.frame_cache_dir is None:
            return None
        name, t = key
        return self.frame_cache_dir / name / f"{kind}_t{int(t)}.npy"

    def _dilate_for(self, name) -> int | None:
        """Effective BG_DILATE for one movie. Returns None when neither a mapping entry nor an"""
        if self._bg_dilate_map:
            return self._bg_dilate_map.get(str(name), self._bg_dilate_eff)
        return self.bg_dilate

    def _neg_path(self, key) -> Path | None:
        if self.neg_cache_dir is None:
            return None
        name, t = key
        d = self._dilate_for(name)
        suffix = "" if not self._bg_dilate_map else f"_d{int(d)}"
        return self.neg_cache_dir / name / f"neg_t{int(t)}{suffix}.npy"

    def _load_img(self, key, required: bool):
        """Pooled+normalized intensity for `key`, or None if unavailable."""
        if key in self._img_missing:
            if required:
                raise KeyError(key)
            return None
        hit = self._img_lru.get(key, default=None)
        if hit is not None:
            return hit
        name, t = key
        path = self._cache_path("img", key)
        if path is not None and path.exists():
            try:
                img = np.load(path, mmap_mode="r")
                self._img_lru[key] = img
                return img
            except Exception:
                pass
        try:
            vol = load_volume(os.path.join(self.data_dir, name + ".zarr"), t)
        except Exception:
            self._img_missing.add(key)
            if required:
                raise
            return None
        img = normalize(pool_xy(vol))
        if path is not None:
            try:
                _atomic_npy(path, img)
                if path.exists():
                    img = np.load(path, mmap_mode="r")
            except Exception as e:
                print(f"frame cache write failed for {path}: {type(e).__name__}: {e}", flush=True)
        self._img_lru[key] = img
        return img

    def _load_lbl(self, key):
        """Pooled int32 instance mask for a key known to be in `_lbl_keys`."""
        hit = self._lbl_lru.get(key, default=None)
        if hit is not None:
            return hit
        name, t = key
        path = self._cache_path("lbl", key)
        if path is not None and path.exists():
            try:
                lbl = np.load(path, mmap_mode="r")
                self._lbl_lru[key] = lbl
                return lbl
            except Exception:
                pass
        lbl = pool_labels(load_seg(seg_file(self.seg_dir, name, t))).astype(np.int32)
        if path is not None:
            try:
                _atomic_npy(path, lbl)
                if path.exists():
                    lbl = np.load(path, mmap_mode="r")
            except Exception as e:
                print(f"frame cache write failed for {path}: {type(e).__name__}: {e}", flush=True)
        self._lbl_lru[key] = lbl
        return lbl

    def _flags_for(self, key):
        if key not in self._flags:
            name, t = key
            self._flags[key] = read_flags(self.seg_dir, name, t)
        return self._flags[key]

    def _build_lineage(self, seg_dir, data_dir):
        """{movie: {track_id: [div frames]}}, {movie: {track_id: set(annotated frames)}}."""
        self._div_frames, self._track_frames = ({}, {})
        for name, ts in discover_movies(seg_dir, data_dir).items():
            divs, frames = ({}, {})
            for t in ts:
                ids = seg_stats(seg_file(seg_dir, name, t))[1]
                ids = ids[(ids > 0) & (ids != BG_LABEL)]
                for i in ids:
                    frames.setdefault(int(i), set()).add(int(t))
                for pid, fl in read_flags(seg_dir, name, t).items():
                    if is_div(fl):
                        divs.setdefault(int(pid), []).append(int(t))
            self._div_frames[name] = {k: sorted(v) for k, v in divs.items()}
            self._track_frames[name] = frames

    def _neg_bg(self, key):
        """confident_background of the CLEAN, FULL-volume image, cached per frame. Never recomputed"""
        hit = self._neg_cache.get(key, default=None)
        if hit is not None:
            return hit
        img = self._img[key]
        path = self._neg_path(key)
        if path is not None and path.exists():
            neg = None
            want = -(-img.size // 8)
            try:
                packed = np.load(path)
                if packed.size == want:
                    neg = np.unpackbits(packed, count=img.size).astype(bool).reshape(img.shape)
                else:
                    print(f"neg cache: {path} is {packed.size} bytes, want {want} — recomputing", flush=True)
            except Exception:
                neg = None
            if neg is not None:
                self._neg_cache[key] = neg
                return neg
        neg = confident_background(img, dilate=self._dilate_for(key[0]), otsu_classes=self.otsu_classes)
        if path is not None:
            try:
                _atomic_npy(path, np.packbits(neg))
            except Exception as e:
                print(f"neg cache write failed for {path}: {type(e).__name__}: {e}", flush=True)
        self._neg_cache[key] = neg
        return neg

    def _ttd_placeholder(self):
        """The (1,1,1,1) stand-in a ttd_targets=False dataset ships instead of three volumes."""
        return torch.zeros((1, 1, 1, 1), dtype=torch.float32)

    def _ttd_target(self, inst, name, t):
        """(ttd, observed, censored) as (1,Z,Y,X) tensors for THIS sample's (possibly"""
        if not self.ttd_targets:
            z = self._ttd_placeholder()
            return (z, z.clone(), z.clone())
        ttd, observed, censored = time_to_division(
            inst, t, self._div_frames.get(name, {}), self._track_frames.get(name, {}), window=self.ttd_window
        )
        return (
            torch.from_numpy(ttd[None].copy()),
            torch.from_numpy(observed[None].astype(np.float32).copy()),
            torch.from_numpy(censored[None].astype(np.float32).copy()),
        )

    def _seed_worker(self):
        """Re-seed once per DataLoader worker. Every worker holds an identically-seeded COPY of"""
        if self._seeded:
            return
        wi = torch.utils.data.get_worker_info()
        self.rng = np.random.default_rng([self.seed, 0 if wi is None else int(wi.id)])
        self._seeded = True

    def _drop_context(self, frames):
        """Replace context channels with the centre frame at `context_dropout` probability."""
        p = 0.0
        if p <= 0.0 or len(frames) == 1:
            return frames
        z = (0,).index(0)
        return [frames[z] if i != z and self.rng.random() < p else f for i, f in enumerate(frames)]

    def __getitem__(self, i):
        key = self.samples[i]
        name, t = key
        img = self._img[key]
        lbl = self._lbl[key]
        if not self.train:
            x = torch.from_numpy(img[None].copy())
            gt, mbg = split_bg(lbl)
            mbg_t = torch.from_numpy(mbg.copy())
            ttd_t, observed_t, censored_t = self._ttd_target(gt, name, t)
            return (x, torch.from_numpy(gt.copy()), ttd_t, observed_t, censored_t, mbg_t)
        self._seed_worker()
        a = self.aug
        neg = self._neg_bg(key)
        nC = len(())
        raw_ctx_imgs = [self._img.get((name, t + o)) for o in ()]
        raw_fut_lbls = [self._lbl.get((name, t + k)) for k in range(1, 0 + 1)]
        have_fut_lbl = [lb is not None for lb in raw_fut_lbls]
        ctx_imgs = [im if im is not None else img for im in raw_ctx_imgs]
        fut_lbls = [lb if lb is not None else np.zeros_like(lbl) for lb in raw_fut_lbls]
        extra = (neg, *ctx_imgs, *fut_lbls)
        img, lbl, ex = augment_geom(img, lbl, self.rng, True, True, True, extra=extra)
        neg, ctx_imgs, fut_lbls = (ex[0], list(ex[1 : 1 + nC]), list(ex[1 + nC : 1 + nC + 0]))
        img = augment_photo(img, self.rng, True, True, False, True, strength=a.get("strength", 1.0))
        ctx_imgs = [
            augment_photo(fi, self.rng, True, True, False, True, strength=a.get("strength", 1.0)) for fi in ctx_imgs
        ]
        inst, mbg = split_bg(lbl)
        flow, fg = masks_to_flows_3d(inst)
        valid = foreground_valid_mask(inst, manual_bg=mbg, bg=neg)
        futures = [split_bg(fl)[0] if have else None for fl, have in zip(fut_lbls, have_fut_lbl)]
        track, tvalid = track_flow(inst, futures, div_children=div_children(self._flags_for(key)))
        it = iter(ctx_imgs)
        frames = [img if o == 0 else next(it) for o in (0,)]
        x = torch.from_numpy(np.ascontiguousarray(np.stack(self._drop_context(frames))))
        flow_t = torch.from_numpy(flow.copy())
        fg_t = torch.from_numpy(fg[None].copy())
        valid_t = torch.from_numpy(valid[None].astype(np.float32).copy())
        ttd_t, observed_t, censored_t = self._ttd_target(inst, name, t)
        return (x, flow_t, fg_t, valid_t, ttd_t, observed_t, censored_t)
