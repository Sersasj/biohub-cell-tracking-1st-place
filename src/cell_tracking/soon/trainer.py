from __future__ import annotations

REPO_ROOT = None
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from cell_tracking.linker.cache import load_movie_list
from cell_tracking.soon.data import (
    BalancedEpochSampler,
    EpochSamplerV2,
    PrecutCropDataset,
    class_log_prior,
    cut_crops,
    geff_items,
    n_params,
    reseed_worker,
    split_items,
    split_items_by_movie,
)
from cell_tracking.soon.checkpoints import save_soon_crop
import copy


class ModelEMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model, decay=0.99875, bias_correction=False):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.bias_correction = bool(bias_correction)
        self.n_updates = 0
        self._raw = [torch.zeros_like(p) for p in self.module.parameters()] if self.bias_correction else None

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        self.n_updates += 1
        if self._raw is None:
            for ema_p, p in zip(self.module.parameters(), model.parameters()):
                ema_p.data.mul_(d).add_(p.data, alpha=1.0 - d)
        else:
            scale = 1.0 / (1.0 - d**self.n_updates)
            for raw, ema_p, p in zip(self._raw, self.module.parameters(), model.parameters()):
                raw.mul_(d).add_(p.data, alpha=1.0 - d)
                ema_p.data.copy_(raw).mul_(scale)
        for ema_b, b in zip(self.module.buffers(), model.buffers()):
            ema_b.data.copy_(b.data)


AMP_DTYPES = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}
TRAIN_AUX_RECALL_EVERY = 8


def _epoch(
    net,
    loader,
    opt,
    device,
    ema=None,
    amp="none",
    scaler=None,
    aux_w=0.5,
    label_smoothing=0.0,
    zero_topk=0,
    aux_tversky=True,
):
    train = opt is not None
    net.train(train)
    total = n = 0.0
    sum_cls = sum_aux = 0.0
    n_stride2 = 0
    aux_hits = []
    ys, ps = ([], [])
    amp_dtype = AMP_DTYPES[str(amp)]
    use_amp = amp_dtype is not None and str(device).startswith("cuda")
    for step, batch in enumerate(loader):
        noisy_src = None
        cls_w = cls_eps = None
        if len(batch) == 7:
            x, y, spheres, frame_mask, noisy_src, cls_w, cls_eps = batch[:7]
            cls_w, cls_eps = (cls_w.to(device), cls_eps.to(device))
            n_stride2 += int((cls_w <= 0).sum().item())
            spheres = spheres.to(device)
            frame_mask = frame_mask.to(device)
            noisy_src = noisy_src.to(device)
        elif len(batch) == 6:
            x, y, spheres, frame_mask, noisy_src, cls_w = batch
            cls_w = cls_w.to(device)
            n_stride2 += int((cls_w < 0.5).sum().item())
            spheres = spheres.to(device)
            frame_mask = frame_mask.to(device)
            noisy_src = noisy_src.to(device)
        elif len(batch) == 5:
            x, y, spheres, frame_mask, noisy_src = batch
            spheres = spheres.to(device)
            frame_mask = frame_mask.to(device)
            noisy_src = noisy_src.to(device)
        elif len(batch) == 4:
            x, y, spheres, frame_mask = batch
            spheres = spheres.to(device)
            frame_mask = frame_mask.to(device)
        else:
            x, y = batch
            spheres = frame_mask = None
        x, y = (x.to(device), y.to(device))
        if train:
            opt.zero_grad(set_to_none=True)
        ac = torch.autocast(device_type="cuda", dtype=amp_dtype or torch.float16, enabled=use_amp)
        ac.__enter__()
        try:
            aux_logit = None
            if spheres is not None:
                logit, aux_logit = net(x, return_aux=True)
            else:
                logit = net(x)
                aux_logit = None
            if cls_w is not None:
                if cls_eps is not None:
                    from cell_tracking.soon.multiquery import smoothed_ce

                    per = smoothed_ce(logit, y, cls_eps, label_smoothing)
                else:
                    per = torch.nn.functional.cross_entropy(
                        logit, y.long(), reduction="none", label_smoothing=label_smoothing
                    )
                cls_loss = (per * cls_w).sum() / cls_w.sum().clamp_min(1.0)
            else:
                cls_loss = torch.nn.functional.cross_entropy(logit, y.long(), label_smoothing=label_smoothing)
            cls_loss_eff = float(1.0) * cls_loss
            loss = cls_loss_eff
            aux_loss = cls_loss * 0.0
            if aux_logit is not None and spheres is not None:
                from cell_tracking.soon.losses import aux_dense_loss
                from cell_tracking.soon.metrics import aux_recall

                aux_loss = aux_dense_loss(
                    aux_logit,
                    spheres,
                    frame_mask,
                    y,
                    noisy_src=noisy_src,
                    ignore=None,
                    zero_topk=zero_topk,
                    tversky=aux_tversky,
                )
                loss = cls_loss_eff + float(aux_w) * aux_loss
                if not train or step % TRAIN_AUX_RECALL_EVERY == 0:
                    pred_np = torch.sigmoid(aux_logit.float()).detach().cpu().numpy()
                    tgt_np = spheres.detach().cpu().numpy()
                    mask_np = frame_mask.detach().cpu().numpy()
                    aux_hits.append(aux_recall(pred_np, tgt_np, mask_np))
        finally:
            ac.__exit__(None, None, None)
        logit = logit.float()
        if train:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            if ema is not None:
                ema.update(net)
        n_rows = len(y)
        total += float(loss.item()) * n_rows
        sum_cls += float(cls_loss.item()) * n_rows
        sum_aux += float(aux_loss.item()) * n_rows
        n += len(y)
        ys.append(y.detach().cpu().numpy())
        ps.append(torch.softmax(logit, dim=-1).detach().cpu().numpy())
    y = np.concatenate(ys) if ys else np.zeros(0)
    p = np.concatenate(ps) if ps else np.zeros(0)
    pred_labels = p.argmax(axis=-1) if len(p) else np.zeros(0)
    acc = float((pred_labels == y).mean()) if len(y) else float("nan")
    extras = {
        "loss_cls": sum_cls / max(n, 1.0),
        "loss_aux": sum_aux / max(n, 1.0),
        "stride2_frac": n_stride2 / max(n, 1.0),
        "aux_recall": float(np.nanmean(aux_hits)) if aux_hits else float("nan"),
    }
    return (total / max(n, 1.0), acc, y, p, extras)


def _collate_for_dataset(dataset):
    """Use the flattening collator whenever the dataset emits per-item sample lists."""
    if bool(getattr(dataset, "multi_query", False)):
        from cell_tracking.soon.multiquery import multi_query_collate

        return multi_query_collate
    return None


def _drop_test4(args, train_items):
    """Exclude TEST4 movies from training."""
    from cell_tracking.common.splits import TEST4

    kept = [r for r in train_items if str(r["movie"]) not in TEST4]
    print(f"TEST4 excluded from train: dropped {len(train_items) - len(kept)} crops", flush=True)
    return kept


def _resolve_holdout(args):
    """Movie holdout list from --fold or --holdout-file. ``(names, tag)`` or ``(None, None)``."""
    if args.fold is not None:
        path = REPO_ROOT / "data" / "splits" / f"fold{args.fold}_val.txt"
        if not path.exists():
            raise FileNotFoundError(f"missing packaged fold list: {path}")
        names = sorted(load_movie_list(str(path)))
        print(f"fold {args.fold}: {path} -> {len(names)} held-out movies", flush=True)
        return (names, f"fold{args.fold}")
    return (None, None)


CONTESTED_LABEL = 3
from cell_tracking.soon.hard_negatives import HARD_NEG_LABEL


def _sampler_label(rec, embryo_slots=None):
    """Sampler slot for a crop: its class, or the contested slot for a ``y=0`` crop"""
    y = int(rec["y"])
    if y == 0 and rec.get("hard_neg"):
        return HARD_NEG_LABEL
    if y == 0 and rec.get("contested") and (not rec.get("frozen")):
        return CONTESTED_LABEL
    if embryo_slots and y in (1, 2) and str(rec.get("movie", "")).startswith(embryo_slots):
        return 10 + y
    return y


class PatienceTracker:
    """Track validation-loss improvement for early stopping."""

    def __init__(self, min_epoch=0):
        self.min_epoch = int(min_epoch or 0)
        self.best = None
        self.best_epoch = None
        self.epochs_since_best = 0

    def update(self, value, epoch, step=1):
        """Record ``value`` at ``epoch``; updates ``best``/``best_epoch`` and resets"""
        if epoch < self.min_epoch:
            return
        if value == value and (self.best is None or self.best != self.best or value < self.best):
            self.best = value
            self.best_epoch = int(epoch)
            self.epochs_since_best = 0
        else:
            self.epochs_since_best += int(step)

    def should_stop(self, patience):
        """Whether ``epochs_since_best`` has reached ``patience`` (0 = never stop)."""
        return int(patience or 0) > 0 and self.epochs_since_best >= int(patience)


POOL_SRCS = ("pseudo_neg", "geff_pool")


def resolve_epoch_samples(value, train_items, num_classes):
    """``--epoch-samples``: ``auto`` = ``num_classes x`` the ratio-sampled GEFF negatives,"""
    v = "auto" if value is None else str(value).strip().lower()
    if v in ("0", "", "none", "auto"):
        n_geff_neg = sum(
            1 for r in train_items if int(r.get("y", 0)) == 0 and r.get("src") not in ("pseudo", *POOL_SRCS)
        )
        return int(3) * int(n_geff_neg)
    return int(v)


def v2_class_mix(args):
    """``{sampler slot: weight}``: interphase 0, mother 1, daughter 2, and with a 4th"""
    w = [float(v) for v in args.class_mix]
    mix = {0: w[0], 1: w[1], 2: w[2]}
    if len(w) == 4:
        mix[HARD_NEG_LABEL] = w[3]
    return mix


def setup_sampler_v2(args, num_classes):
    """``--sampler v2``: per-class draws for a fixed ``--samples-per-epoch``. Under"""
    from cell_tracking.soon.data import mix_counts

    hard = bool(getattr(args, "hard_neg_list", None))
    if len(args.class_mix) != (4 if hard else 3):
        raise SystemExit(
            "--sampler v2 needs --with-daughters and --class-mix INTERPHASE MOTHER DAUGHTER, plus a 4th HARD weight exactly when --hard-neg-list is given"
        )
    counts = mix_counts(args.samples_per_epoch, v2_class_mix(args))
    if getattr(args, "neg_stream", 0):
        shard = (counts[0])
        if args.neg_stream != shard:
            reuse = (
                ""
                if shard == counts[0]
                else f"; capped for RAM, each negative drawn {counts[0] / shard:.2f}x per epoch"
            )
            print(
                f"sampler v2: --neg-stream {args.neg_stream} -> {shard} (epoch draws {counts[0]} negatives{reuse})",
                flush=True,
            )
            args.neg_stream = shard
    return counts


DEFAULT_NEG_POOL_CAP = 50000


def resolve_neg_pool_cap(value, epochs, per_class):
    """``--neg-pool-cap``: an int caps the train negative pool (default"""
    v = str(DEFAULT_NEG_POOL_CAP) if value is None else str(value).strip().lower()
    if v == "none":
        return None
    if v == "epochs":
        return int(epochs) * int(per_class)
    return int(v)


def cap_negative_pool(items, total_cap, seed=0):
    """Subsample ``POOL_SRCS`` rows so the total train negative count stays at or below"""
    if total_cap is None:
        return (items, 0)
    n_fixed_neg = sum(
        1 for r in items if int(r.get("y", 0)) == 0 and r.get("src") not in POOL_SRCS and (not r.get("hard_neg"))
    )
    pool_idx = [i for i, r in enumerate(items) if r.get("src") in POOL_SRCS and (not r.get("hard_neg"))]
    allowed = max(0, int(total_cap) - n_fixed_neg)
    if len(pool_idx) <= allowed:
        return (items, 0)
    rng = np.random.default_rng(seed)
    keep = {int(i) for i in rng.choice(pool_idx, size=allowed, replace=False)}
    dropped = len(pool_idx) - len(keep)
    out = [r for i, r in enumerate(items) if r.get("src") not in POOL_SRCS or r.get("hard_neg") or i in keep]
    return (out, dropped)


def _main_geff(args, device, rng, crop_size, wandb_run=None):
    """Crops cut at GEFF coordinates. No painted mask is required for any of them."""

    meta = {}
    stride_role_max = max(
        [int(3)]
        + [
            int(getattr(args, name, 1) or 1)
            for name in (
                "stride_multi_interphase_prev_max_offset",
                "stride_multi_interphase_next_max_offset",
                "stride_multi_mother_prev_max_offset",
                "stride_multi_mother_next_max_offset",
                "stride_multi_daughter_prev_max_offset",
                "stride_multi_daughter_next_max_offset",
            )
        ]
    )
    items = geff_items(
        args.data_dir,
        horizon=1,
        neg_ratio=10.0,
        max_neg_frames=400,
        with_daughters=True,
        rng=np.random.default_rng(0),
        neg_pool="all",
        det_cache_dir=None,
        det_cache_missing="error",
        cand_own_match_um=float(0.0),
        pos_sites="geff" == "det",
        stride2=stride_role_max >= 2,
        stride3=stride_role_max >= 3,
        stride_multi_prev_max_offset=stride_role_max,
        stride_multi_next_max_offset=stride_role_max,
    )
    n_soon = sum(1 for r in items if r["y"] == 1)
    n_daug = sum(1 for r in items if r["y"] == 2)
    n_pool = sum(1 for r in items if r.get("src") == "geff_pool")
    n_not = sum(1 for r in items if r["y"] == 0) - n_pool
    print(
        f"{'geff'} crops: {len(items)}  soon={n_soon}  daughter={n_daug}  not={n_not} pool={n_pool} (horizon={1})",
        flush=True,
    )
    val_emb = str("6bba")
    holdout, holdout_tag = _resolve_holdout(args)
    if holdout:
        train_items, val_items, how = split_items_by_movie(items, holdout)
        how = f"{holdout_tag} ({how})"
    else:
        train_items, val_items, how = split_items(items, val_frac=0.2, seed=0, mode="auto", val_embryo=val_emb)
    train_items = _drop_test4(args, train_items)
    hard_keys = {}
    if getattr(args, "hard_neg_list", None):
        from cell_tracking.soon.hard_negatives import load_keys, tag_items

        hard_keys = {k: v for k, v in load_keys(args.hard_neg_list).items() if v >= float(0.0)}
        n_tr = tag_items(train_items, hard_keys)
        n_va = 0
        print(
            f"hard negatives (p_mother >= {0.0}): {len(hard_keys)} listed, {n_tr} tagged in train, {n_va} in val",
            flush=True,
        )
    val_items = [r for r in val_items if r.get("src") != "geff_pool" or r.get("hard_neg")]
    if not train_items or not val_items:
        raise SystemExit(f"split {how!r} leaves one side empty")
    v2_counts = setup_sampler_v2(args, 3) if getattr(args, "sampler", "v1") == "v2" else None
    _pre_epoch_samples = args.samples_per_epoch if v2_counts else resolve_epoch_samples("auto", train_items, 3)
    _per_class = max(1, _pre_epoch_samples // 3)
    cap_arg = getattr(args, "neg_pool_cap", None)
    if cap_arg is None and getattr(args, "neg_stream", 0):
        cap_arg = "none"
    neg_cap = resolve_neg_pool_cap(cap_arg, args.epochs, _per_class)
    train_items, n_neg_dropped = cap_negative_pool(train_items, neg_cap, seed=0)
    if n_neg_dropped:
        n_kept = sum(1 for r in train_items if r.get("src") in POOL_SRCS)
        print(f"neg_pool_cap: dropped {n_neg_dropped} pool negatives, kept {n_kept} (cap={neg_cap})", flush=True)
    for lab, rs in (("train", train_items), ("val", val_items)):
        p = sum(1 for r in rs if r["y"] == 1)
        d = sum(1 for r in rs if r["y"] == 2)
        print(f"  {lab:5s} ({how}): {len(rs):6d} crops = {p} soon + {d} daughter + {len(rs) - p - d} not", flush=True)
    margin = tuple(int(j) for j in [3, 16, 16])
    temporal = 2 >= 2
    window = int(3) if temporal else 1
    n_intensity = window if temporal else 1
    in_ch = n_intensity
    fourth_ch = "gaussian"
    in_ch += 1
    stride_multi_prob = float(0.3)
    stride_multi_max_offset = int(3)
    train_window = window + 2 * (stride_multi_max_offset - 1)
    crop_workers = int(getattr(args, "crop_workers", 1))
    if not (temporal and window == 3) or True is False:
        raise SystemExit("--stride-multi-prob needs --context 2 --window 3 and --no-crop-cache")
    neg_stream = int(getattr(args, "neg_stream", 0) or 0)
    val_margin = margin
    crops_tr = (
        None
        if neg_stream
        else cut_crops(
            train_items,
            args.data_dir,
            crop_size,
            margin=margin,
            temporal=temporal,
            device=device,
            window=train_window if temporal else None,
            xy_pool=1,
            num_workers=crop_workers,
        )
    )
    val_margin = (0, 0, 0)
    crops_va = cut_crops(
        val_items,
        args.data_dir,
        crop_size,
        margin=val_margin,
        temporal=temporal,
        device=device,
        window=window if temporal else None,
        xy_pool=1,
        num_workers=crop_workers,
    )
    print("crop cache: disabled (--no-crop-cache), crops held in RAM only", flush=True)
    epoch_samples = args.samples_per_epoch if v2_counts else resolve_epoch_samples("auto", train_items, 3)
    stream = None
    if neg_stream:
        from cell_tracking.soon.data import NegativeStream, build_norm_tables

        norm_dir = os.path.join(args.seg_dir, "cache", "frame_norm")
        build_norm_tables(args.data_dir, {r["movie"] for r in train_items}, norm_dir, num_workers=crop_workers)

        def _cut_train(its):
            return cut_crops(
                its,
                args.data_dir,
                crop_size,
                margin=margin,
                temporal=temporal,
                window=train_window if temporal else None,
                xy_pool=1,
                num_workers=crop_workers,
                verbose=False,
                norm_dir=norm_dir,
                chunk_size=-(-len(its) // max(1, crop_workers)),
            )

        stream = NegativeStream(train_items, _cut_train, neg_stream, seed=0, depth=int(1))
        crops_tr = stream.pos_crops
        print(
            f"neg-stream: {len(stream.pos)} positives resident ({stream.pos_crops.nbytes / 1000000000.0:.2f} GB), negatives rotate through {stream.shard} of {len(stream.neg)} (~{stream.shard * stream.pos_crops[0].nbytes / 1000000000.0:.2f} GB per shard, two alive), a random shard per epoch",
            flush=True,
        )
    train_ds = PrecutCropDataset(
        crops_tr,
        stream.pos if stream else train_items,
        crop_size=crop_size,
        margin=margin,
        aug=True,
        rng=rng,
        rot90=bool(1),
        gaussian_jitter=tuple([1.0, 2.0, 2.0]),
        intensity_noise=float(0.05),
        n_intensity=n_intensity,
        stride_multi_prob=stride_multi_prob,
        stride_multi_max_offset=stride_multi_max_offset,
        stride_multi_interphase_only=bool(True),
        stride_multi_interphase_prev_max_offset=None,
        stride_multi_interphase_next_max_offset=None,
        stride_multi_mother_prev_max_offset=None,
        stride_multi_mother_next_max_offset=None,
        stride_multi_daughter_prev_max_offset=None,
        stride_multi_daughter_next_max_offset=None,
        xy_pool=1,
        continuation_margin=[2.0, 5.0, 5.0],
        teacher_supervised=bool(True),
        stride_cls=bool(True),
        affine_prob=float(getattr(args, "aug_affine_prob", 0.0)),
        rotate_deg=float(45.0),
        scale_range=tuple([0.85, 1.15]),
        gamma_prob=float(getattr(args, "aug_gamma_prob", 0.0)),
        gamma_range=tuple([0.7, 1.5]),
        blur_prob=float(getattr(args, "aug_blur_prob", 0.0)),
        blur_sigma=tuple([0.5, 1.0]),
        lowres_prob=float(getattr(args, "aug_lowres_prob", 0.0)),
        lowres_range=tuple([0.5, 1.0]),
        teacher_aug=bool(getattr(args, "teacher_aug", False)),
    )
    if stream is not None:
        cut_s, _ = stream.swap_into(train_ds, prefetch=args.epochs > 1)
        print(f"neg-stream: first shard cut in {cut_s:.0f}s", flush=True)
    print(
        f"continuation guard (margin ZYX {[2.0, 5.0, 5.0]} native vox, plain view): {train_ds.continuation_reach_stats()}",
        flush=True,
    )
    mq_collate = _collate_for_dataset(train_ds)
    cuda = str(device).startswith("cuda")
    v2_sampler = []

    def _train_loader(seed):
        """Sampler + loader over ``train_ds.items`` (rebuilt per shard under --neg-stream)."""
        its = train_ds.items
        if v2_counts:
            ys = [HARD_NEG_LABEL if int(r["y"]) == 0 and r.get("hard_neg") else int(r["y"]) for r in its]
            if v2_sampler:
                v2_sampler[0].set_labels(ys)
            else:
                v2_sampler.append(
                    EpochSamplerV2(
                        ys, epoch_samples, v2_class_mix(args), seed=seed, stream_negatives=stream is not None
                    )
                )
            return (
                v2_sampler[0],
                DataLoader(
                    train_ds,
                    batch_size=16,
                    sampler=v2_sampler[0],
                    num_workers=args.num_workers,
                    drop_last=False,
                    collate_fn=mq_collate,
                    pin_memory=cuda,
                    worker_init_fn=reseed_worker,
                ),
            )
        emb = None
        labels = [_sampler_label(r, emb) for r in its] if hard_keys or emb else None
        if labels is not None and (not False):
            labels = [int(r["y"]) if l == CONTESTED_LABEL else l for r, l in zip(its, labels)]
        sampler = BalancedEpochSampler(
            [int(r["y"]) for r in its], epoch_samples, seed=seed, sampler_labels=labels, slot_weights=None
        )
        return (
            sampler,
            DataLoader(
                train_ds,
                batch_size=16,
                sampler=sampler,
                num_workers=args.num_workers,
                drop_last=False,
                collate_fn=mq_collate,
                pin_memory=cuda,
                worker_init_fn=reseed_worker,
            ),
        )

    epoch_sampler, train_loader = _train_loader(0)
    n_neg = sum(1 for r in train_items if int(r["y"]) == 0)
    n_resident = n_neg if stream is None else sum(1 for r in train_ds.items if int(r["y"]) == 0)
    priors = {
        "train_prior": class_log_prior(train_items, 3).tolist(),
        "sampler": "balance_epoch",
        "epoch_samples": len(epoch_sampler),
        "sample_prior": np.log(np.full(3, 1.0 / 3)).astype(np.float32).tolist(),
    }
    if v2_counts:
        mix = np.asarray(args.class_mix, dtype=np.float64)
        cls_mix = mix[:3].copy()
        cls_mix[0] += mix[3:].sum()
        priors.update(
            sampler="v2",
            class_mix=[float(w) for w in mix],
            sample_prior=np.log(cls_mix / cls_mix.sum()).astype(np.float32).tolist(),
        )
        n_hard = sum(1 for r in train_items if int(r["y"]) == 0 and r.get("hard_neg"))
        n_pos = {c: sum(1 for r in train_items if int(r["y"]) == c) for c in (1, 2)}
        print(
            f"sampler v2: {epoch_sampler.n_samples} samples/epoch ({-(-epoch_sampler.n_samples // 16)} steps at batch {16}), per class {v2_counts}; each mother {v2_counts[1] / max(n_pos[1], 1):.2f}x and each daughter {v2_counts[2] / max(n_pos[2], 1):.2f}x per epoch, without replacement; random negatives {n_neg - n_hard} covered once every {(n_neg - n_hard) / max(v2_counts[0], 1):.1f} epochs"
            + (
                f"; {n_hard} hard negatives, each {v2_counts[HARD_NEG_LABEL] / max(n_hard, 1):.2f}x per epoch"
                if HARD_NEG_LABEL in v2_counts
                else ""
            ),
            flush=True,
        )
    else:
        print(
            f"balanced train: {len(epoch_sampler)} samples/epoch, {epoch_sampler.per_class} per class, negatives pool {n_neg} (covered once every {n_neg / max(min(epoch_sampler.per_class, n_resident), 1):.1f} epochs)",
            flush=True,
        )
    val_ds = PrecutCropDataset(
        crops_va, val_items, crop_size=crop_size, margin=val_margin, aug=False, n_intensity=n_intensity, xy_pool=1
    )
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=args.num_workers, pin_memory=cuda)
    from cell_tracking.soon.model import SiameseSpaceTimeSoonNet

    hier = bool(False)
    indep = bool(False)
    role_masked = bool(False)
    role_thresh = float(0.2)
    regs = int(getattr(args, "st_registers", 0))
    swiglu = bool(True)
    lscale = float(0.0)
    rope = bool(True)
    rope_base = float(32.0)
    net = SiameseSpaceTimeSoonNet(
        **dict(base=16, feat_dim=96, num_classes=3),
        nheads=int(4),
        num_layers=int(4),
        dropout=float(0.2),
        num_registers=regs,
        rope_base=rope_base,
        crop_size=crop_size,
    ).to(device)
    priors["nheads"] = net.nheads
    priors["num_layers"] = net.num_layers
    priors["causal"] = net.causal
    priors["query_tag"] = bool(True)
    priors["hierarchical"] = hier
    priors["independent_heads"] = indep
    priors["role_masked"] = role_masked
    priors["role_ball_thresh"] = role_thresh
    priors["st_registers"] = regs
    priors["st_swiglu"] = swiglu
    priors["st_layerscale"] = lscale
    priors["st_rope"] = rope
    priors["st_rope_base"] = rope_base
    priors["encoder"] = "cnn"
    priors["encoder_kw"] = dict(net.encoder_kw)
    priors["aux_spheres"] = bool(True)
    priors["aux_w"] = float(2.0)
    priors["aux_class_aware"] = bool(True)
    priors["xy_pool"] = int(1)
    priors["aux_zero_topk"] = int(512)
    priors["stride_multi_prob"] = float(0.3)
    priors["stride_multi_max_offset"] = int(3)
    priors["stride_multi_interphase_only"] = bool(True)
    for role in ("interphase", "mother", "daughter"):
        for side in ("prev", "next"):
            key = f"stride_multi_{role}_{side}_max_offset"
            priors[key] = getattr(args, key, None)
    print(
        f"SiameseSpaceTimeSoonNet base={16} feat_dim={96} num_classes={3} params={n_params(net)} n_frames={window} grid={net._grid} n_tokens={net.n_tokens} layers={net.num_layers} heads={net.nheads} causal={net.causal} attn={'softmax'} encoder={'cnn'}{(net.encoder_kw if net.encoder_kw else '')} registers={regs} swiglu={swiglu} layerscale={lscale} rope={rope} (base={rope_base}) hierarchical={hier} independent_heads={indep} role_masked={role_masked} (ball_thresh={role_thresh}) aux_spheres={bool(True)}",
        flush=True,
    )
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.1)
    warmup_epochs = 5
    warmup_sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    t_max = max(1, args.epochs - warmup_epochs)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max, eta_min=0.001 * 0.05)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
    )
    print(
        f"Warmup + CosineAnnealingLR enabled: warmup={warmup_epochs} epochs, T_max={t_max}, eta_min={0.001 * 0.05:g}",
        flush=True,
    )
    ema = None
    steps_per_epoch = len(train_loader)
    total_window_steps = float(2.0) * max(1, steps_per_epoch)
    decay = max(0.0, min(0.9999, 1.0 - 1.0 / total_window_steps))
    ema = ModelEMA(net, decay=decay, bias_correction=bool(False))
    print(
        f"ModelEMA enabled: window={2.0:.1f} epochs ({total_window_steps:.0f} steps), step_decay={decay:.6f} bias_correction={ema.bias_correction}",
        flush=True,
    )
    best, best_path = (None, args.out.replace("last.pt", "best.pt"))
    patience_tracker = PatienceTracker(min_epoch=10)
    amp = str(getattr(args, "amp", "none"))
    if amp != "none" and (not str(device).startswith("cuda")):
        print(f"--amp {amp} ignored: device {device} is not CUDA", flush=True)
        amp = "none"
    if amp == "bf16" and (not torch.cuda.is_bf16_supported()):
        raise SystemExit("--amp bf16: this GPU has no bf16 support (T4/P100); use --amp fp16")
    scaler = torch.amp.GradScaler("cuda") if amp == "fp16" else None
    priors["amp"] = amp
    if amp != "none":
        print(f"mixed precision: --amp {amp}" + (" (GradScaler)" if scaler else ""), flush=True)
    for epoch in range(1, args.epochs + 1):
        if stream is not None and epoch > 1:
            cut_s, wait_s = stream.swap_into(train_ds, prefetch=epoch < args.epochs)
            epoch_sampler, train_loader = _train_loader(epoch)
            print(
                f"neg-stream: epoch {epoch} shard (cut {cut_s:.0f}s in the background, waited {wait_s:.0f}s)",
                flush=True,
            )
        tr_loss, tr_acc, tr_y, tr_p, tr_ex = _epoch(
            net,
            train_loader,
            opt,
            device,
            ema=ema,
            amp=amp,
            scaler=scaler,
            aux_w=float(2.0),
            label_smoothing=float(0.1),
            zero_topk=int(512),
            aux_tversky="bce_tversky" == "bce_tversky",
        )
        eval_net = ema.module if ema is not None else net
        va_loss, va_acc, y, p, va_ex = _epoch(
            eval_net,
            val_loader,
            None,
            device,
            aux_w=float(2.0),
            zero_topk=int(512),
            aux_tversky="bce_tversky" == "bce_tversky",
        )
        select = float(va_loss)
        row = {
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "train_cls_loss": tr_ex["loss_cls"],
            "val_cls_loss": va_ex["loss_cls"],
            "train_aux_loss": tr_ex["loss_aux"],
            "val_aux_loss": va_ex["loss_aux"],
            "val_accuracy": va_acc,
            "val_aux_recall": va_ex["aux_recall"],
            "lr": opt.param_groups[0]["lr"],
        }
        print(
            f"epoch {epoch:03d} train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_cls={va_ex['loss_cls']:.4f} val_aux={va_ex['loss_aux']:.4f} val_acc={va_acc:.3f} aux_recall={va_ex['aux_recall']:.3f} lr={row['lr']:.2e}",
            flush=True,
        )
        if wandb_run is not None:
            wandb_run.log(row, step=epoch)
        patience_tracker.update(select, epoch)
        if epoch >= 10 and select == select and (best is None or best != best or select < best):
            best = select
            save_soon_crop(
                best_path,
                eval_net,
                crop_size=crop_size,
                features="intensity",
                pool=2,
                context=2,
                fourth_channel=fourth_ch,
                train_loss=tr_loss,
                val_loss=va_loss,
                best_epoch=epoch,
                extra=priors,
            )
        save_soon_crop(
            args.out,
            eval_net,
            crop_size=crop_size,
            features="intensity",
            pool=2,
            context=2,
            fourth_channel=fourth_ch,
            extra=priors,
        )
        if scheduler is not None:
            scheduler.step()
        if patience_tracker.should_stop(20):
            print(
                f"early stop: no val_loss improvement for {patience_tracker.epochs_since_best} epochs, best epoch {patience_tracker.best_epoch}",
                flush=True,
            )
            break
    best_str = "n/a" if best is None else f"{best:.4f}"
    print(f"best val_loss={best_str} -> {best_path}", flush=True)
    if wandb_run is not None:
        wandb_run.summary.update({"best_epoch": patience_tracker.best_epoch, "best_val_loss": best})
    if meta:
        print(f"deployment meta: {meta}", flush=True)
    return 0
