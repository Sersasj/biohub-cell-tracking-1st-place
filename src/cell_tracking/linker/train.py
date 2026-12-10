from __future__ import annotations
import contextlib
import hashlib
import json
import math
import os
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from cell_tracking.linker.dataset import FramePairDataset, collate_frame_pairs
from cell_tracking.linker.eval_edge import preflight_node_recall_cache
from cell_tracking.linker.loss import categorical_config_loss, child_config_loss, compute_batch_loss
from cell_tracking.linker.model import CHECKPOINT_METADATA, UnetCellPoseEdgeTransformer as UnetCellPoseEdgeTransformer

DEFAULT_TRAIN_CONFIG = {
    "feat_dim": 39,
    "hidden_dim": 128,
    "n_heads": 4,
    "n_blocks": 4,
    "mlp_ratio": 2.0,
    "dropout": 0.3,
    "pair_chunk_size": 32,
    "loss": "dual_nll",
    "seed": 0,
    "lr": 0.0001,
    "weight_decay": 0.01,
    "batch_size": 4,
    "epochs": 10,
    "max_match_distance_um": 5.0,
    "support_mode": "local",
    "support_radius_um": 30.0,
    "support_k": 16,
    "fork_hidden_dim": 64,
    "fork_topk": 16,
    "fork_train_topk": 16,
    "fork_max_children": 32,
    "fork_negatives_per_source": 16,
    "fork_config_loss_weight": 1.0,
    "fork_child_loss_weight": 1.0,
    "fork_kind_unwarp": True,
    "fork_kind_tolerance": True,
    "fork_kind_label_smoothing": 0.0,
    "fork_gap_supervision": True,
    "fork_loss": "marginal",
    "min_prob": 0.0,
    "gaps": [1, 2],
    "gap_weights": [0.75, 0.25],
    "gap_mode": "append",
    "gap_resample_per_epoch": True,
    "ema_decay": 0.9999,
    "ema_bias_correction": True,
    "oversample_divisions": 8,
    "flow_kind": "local_c2f",
    "flow_k": 20,
    "lr_schedule": "cosine",
    "lr_min_ratio": 0.01,
    "attn_radius_um": 30.0,
    "attn_k": 16,
}
LR_SCHEDULES = ("constant", "cosine")


class EMA:
    """Exponential moving average of the edge head's weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, bias_correction: bool = False):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.bias_correction = bool(bias_correction)
        self.n_updates = 0
        self.shadow = {
            k: torch.zeros_like(v) if self.bias_correction and v.dtype.is_floating_point else v.detach().clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        if getattr(self, "_model", None) is not model:
            live = model.state_dict()
            self._model = model
            self._float = (
                [self.shadow[k] for k, v in live.items() if v.dtype.is_floating_point],
                [v for v in live.values() if v.dtype.is_floating_point],
            )
            self._other = [(self.shadow[k], v) for k, v in live.items() if not v.dtype.is_floating_point]
        shadow, live = self._float
        torch._foreach_mul_(shadow, self.decay)
        torch._foreach_add_(shadow, live, alpha=1.0 - self.decay)
        for s, v in self._other:
            s.copy_(v)
        self.n_updates += 1

    def state_dict(self) -> dict:
        if not self.bias_correction or self.n_updates == 0:
            return {k: v.clone() for k, v in self.shadow.items()}
        scale = 1.0 / (1.0 - self.decay**self.n_updates)
        return {k: v * scale if v.dtype.is_floating_point else v.clone() for k, v in self.shadow.items()}

    @contextlib.contextmanager
    def swapped(self, model: torch.nn.Module):
        """Run a block with the averaged weights in place, then restore the live ones."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.state_dict())
        try:
            yield model
        finally:
            model.load_state_dict(backup)


def build_model(config: dict | None = None) -> UnetCellPoseEdgeTransformer:
    model = UnetCellPoseEdgeTransformer(
        feat_dim=int(39),
        hidden_dim=int(128),
        n_heads=int(4),
        n_blocks=int(4),
        mlp_ratio=float(2.0),
        dropout=float(0.3),
        pair_chunk_size=32,
        fork_hidden_dim=int(64),
        fork_topk=int(16),
        fork_train_topk=int(16),
        attn_radius_um=float(30.0),
        attn_k=int(16),
    )
    model.soon_hidden_two_role = bool(False)
    return model


def save_checkpoint(
    out_dir: Path | str, model: UnetCellPoseEdgeTransformer, config: dict, *, epoch: int, loss: float
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {**config, **CHECKPOINT_METADATA}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    path = out_dir / f"edge_epoch{int(epoch):03d}.pt"
    torch.save({"epoch": epoch, "loss": loss, "model": model.state_dict()}, path)
    best = out_dir / "edge_best.pt"
    if not best.is_file():
        torch.save({"epoch": epoch, "loss": loss, "model": model.state_dict()}, best)
    return path


def batch_loss(
    model: UnetCellPoseEdgeTransformer,
    batch: dict,
    device: torch.device,
    loss_kind: str = "ce",
    neg_weight: float = 1.0,
    **loss_kw,
) -> torch.Tensor:
    """Forward one collated batch and return its loss."""
    loss_kw.pop("fork_config_loss_weight", None)
    loss_kw.pop("fork_child_loss_weight", None)
    loss_kw.pop("fork_loss", None)
    config_loss = categorical_config_loss
    loss_kw.pop("fork_kind_focal_gamma", None)
    config_loss_kw = {}
    loss_kw.pop("fork_kind_weight", None)
    loss_kw.pop("fork_kind_unwarp", None)
    loss_kw.pop("fork_kind_tolerance", None)
    loss_kw.pop("fork_kind_label_smoothing", None)
    loss_kw.pop("fork_gap_supervision", None)
    kw = batch["parent_kind_weight"].to(device, non_blocking=True)
    if kw is not None:
        config_loss_kw["kind_weight"] = kw
    loss_kw.pop("struct_loss", None)
    loss_kw.pop("struct_loss_solver", None)
    loss_kw.pop("thief_rows", None)
    dev = {
        k: batch[k].to(device, non_blocking=True)
        for k in (
            "feat_t",
            "feat_t1",
            "coords_t",
            "coords_t1",
            "volumes_t",
            "volumes_t1",
            "target",
            "mask_t",
            "mask_t1",
        )
    }
    vel_t = batch["vel_t"].to(device, non_blocking=True) if "vel_t" in batch else None
    flow_t = batch["flow_t"].to(device, non_blocking=True) if "flow_t" in batch else None
    support_mask = batch["support_mask"].to(device, non_blocking=True) if "support_mask" in batch else None
    if support_mask is not None:
        support_mask = support_mask | (dev["target"] > 0)
    soon_t = batch["soon_t"].to(device, non_blocking=True) if "soon_t" in batch else None
    soon_t1 = batch["soon_t1"].to(device, non_blocking=True) if "soon_t1" in batch else None
    if (
        getattr(model, "soon_fork", False) or getattr(model, "soon_node", False) or getattr(model, "soon_pair", False)
    ) and soon_t is None:
        raise ValueError(
            "model needs soon scores (soon_fork/soon_node/soon_pair) but the batch carries no soon_t -- pass --soon-fork-dir"
        )
    intensity_t = batch["intensity_t"].to(device, non_blocking=True) if "intensity_t" in batch else None
    intensity_t1 = batch["intensity_t1"].to(device, non_blocking=True) if "intensity_t1" in batch else None
    if (getattr(model, "intensity_pair", False) or getattr(model, "intensity_fork", False)) and intensity_t is None:
        raise ValueError(
            "model needs intensity features (intensity_pair/intensity_fork) but the batch carries no intensity_t -- pass --intensity-dir"
        )
    intensity_raw_sum_t = (
        batch["intensity_raw_sum_t"].to(device, non_blocking=True) if "intensity_raw_sum_t" in batch else None
    )
    intensity_raw_sum_t1 = (
        batch["intensity_raw_sum_t1"].to(device, non_blocking=True) if "intensity_raw_sum_t1" in batch else None
    )
    if getattr(model, "intensity_fork", False) and intensity_raw_sum_t is None:
        raise ValueError(
            "model needs intensity_fork but the batch carries no intensity_raw_sum_t -- pass --intensity-dir"
        )
    occ_next = batch["occ_next"].to(device, non_blocking=True) if "occ_next" in batch else None
    has_next = batch["has_next"].to(device, non_blocking=True) if "has_next" in batch else None
    occ_prev = batch["occ_prev"].to(device, non_blocking=True) if "occ_prev" in batch else None
    has_prev = batch["has_prev"].to(device, non_blocking=True) if "has_prev" in batch else None
    peak_next = batch["peak_next"].to(device, non_blocking=True) if "peak_next" in batch else None
    next_maps = batch["next_maps"].to(device, non_blocking=True) if "next_maps" in batch else None
    occ_fork_next = batch["occ_fork_next"].to(device, non_blocking=True) if "occ_fork_next" in batch else None
    occ_fork_has_next = (
        batch["occ_fork_has_next"].to(device, non_blocking=True) if "occ_fork_has_next" in batch else None
    )
    occ_fork_prev = batch["occ_fork_prev"].to(device, non_blocking=True) if "occ_fork_prev" in batch else None
    occ_fork_has_prev = (
        batch["occ_fork_has_prev"].to(device, non_blocking=True) if "occ_fork_has_prev" in batch else None
    )
    if getattr(model, "occupancy_pair", False) and occ_next is None:
        raise ValueError("model needs occupancy_pair but the batch carries no occ_next -- pass --occupancy-dir")
    if (
        getattr(model, "occupancy_fork", False)
        and (not getattr(model, "occupancy_fork_daughter", False))
        and (occ_next is None)
    ):
        raise ValueError("model needs occupancy_fork but the batch carries no occ_next -- pass --occupancy-dir")
    if getattr(model, "occupancy_fork_daughter", False) and occ_fork_next is None:
        raise ValueError(
            "model needs occupancy_fork_daughter but the batch carries no occ_fork_next -- pass --occupancy-division-dir"
        )
    soon_tm2 = batch["soon_tm2"].to(device, non_blocking=True) if "soon_tm2" in batch else None
    soon_tm1 = batch["soon_tm1"].to(device, non_blocking=True) if "soon_tm1" in batch else None
    soon_tp2 = batch["soon_tp2"].to(device, non_blocking=True) if "soon_tp2" in batch else None
    soon_has_tm2 = batch["soon_has_tm2"].to(device, non_blocking=True) if "soon_has_tm2" in batch else None
    soon_has_tm1 = batch["soon_has_tm1"].to(device, non_blocking=True) if "soon_has_tm1" in batch else None
    soon_has_tp2 = batch["soon_has_tp2"].to(device, non_blocking=True) if "soon_has_tp2" in batch else None
    if getattr(model, "soon_temporal", False) and soon_tm1 is None:
        raise ValueError(
            "model needs temporal soon scores (soon_temporal) but the batch carries no soon_tm1 -- pass --soon-temporal"
        )
    edge_context = None
    if getattr(model, "edge_context_pool", False):
        if "ctx_has_prev" not in batch:
            raise ValueError(
                "model needs temporal context (edge_context_pool) but the batch carries no ctx_has_prev -- pass --edge-context-pool"
            )
        edge_context = {k: batch[k].to(device, non_blocking=True) for k in batch if k.startswith("ctx_")}
    soon_hidden_t = batch["soon_hidden_t"].to(device, non_blocking=True) if "soon_hidden_t" in batch else None
    soon_hidden_t1 = batch["soon_hidden_t1"].to(device, non_blocking=True) if "soon_hidden_t1" in batch else None
    if int(getattr(model, "soon_hidden_dim", 0)) > 0 and soon_hidden_t is None:
        raise ValueError(
            "model needs soon hidden states (soon_hidden_dim > 0) but the batch carries no soon_hidden_t -- pass --soon-hidden and point --soon-fork-dir at a sidecar built with --emit-hidden"
        )
    parent_kind = batch["parent_kind"].to(device, non_blocking=True) if "parent_kind" in batch else None
    parent_child1 = batch["parent_child1"].to(device, non_blocking=True) if "parent_child1" in batch else None
    parent_child2 = batch["parent_child2"].to(device, non_blocking=True) if "parent_child2" in batch else None
    parent_mask = batch["parent_mask"].to(device, non_blocking=True) if "parent_mask" in batch else None
    child_parent = batch["child_parent"].to(device, non_blocking=True) if "child_parent" in batch else None
    child_null = batch["child_null"].to(device, non_blocking=True) if "child_null" in batch else None
    child_mask = batch["child_mask"].to(device, non_blocking=True) if "child_mask" in batch else None
    sister_key = batch["sister_key"].to(device, non_blocking=True) if "sister_key" in batch else None
    sister_logit = batch["sister_logit"].to(device, non_blocking=True) if "sister_logit" in batch else None
    if getattr(model, "sister_feats", False) and sister_key is None:
        raise ValueError("model needs sister features but the batch carries no sister_key -- pass --sister-dir")
    birth_target = (
        batch["birth_target"].to(device, non_blocking=True) if model.no_parent and "birth_target" in batch else None
    )
    want_match = bool(False)
    want_fork = bool(getattr(model, "fork_head", False))
    force_edges = dev["target"] > 0 if getattr(model, "edge_attention", False) else None
    out = model(
        dev["feat_t"],
        dev["feat_t1"],
        dev["coords_t"],
        dev["coords_t1"],
        dev["volumes_t"],
        dev["volumes_t1"],
        mask_t=dev["mask_t"],
        mask_t1=dev["mask_t1"],
        vel_t=vel_t,
        flow_t=flow_t,
        pair_mask=support_mask,
        return_birth=model.no_parent,
        return_matchability=want_match,
        force_edges=force_edges,
        return_fork=want_fork,
        soon_t=soon_t,
        soon_t1=soon_t1,
        intensity_t=intensity_t,
        intensity_t1=intensity_t1,
        intensity_raw_sum_t=intensity_raw_sum_t,
        intensity_raw_sum_t1=intensity_raw_sum_t1,
        occ_next=occ_next,
        has_next=has_next,
        occ_prev=occ_prev,
        has_prev=has_prev,
        peak_next=peak_next,
        next_maps=next_maps,
        occ_fork_next=occ_fork_next,
        occ_fork_has_next=occ_fork_has_next,
        occ_fork_prev=occ_fork_prev,
        occ_fork_has_prev=occ_fork_has_prev,
        soon_hidden_t=soon_hidden_t,
        soon_hidden_t1=soon_hidden_t1,
        soon_tm2=soon_tm2,
        soon_tm1=soon_tm1,
        soon_tp2=soon_tp2,
        soon_has_tm2=soon_has_tm2,
        soon_has_tm1=soon_has_tm1,
        soon_has_tp2=soon_has_tp2,
        sister_key=sister_key,
        sister_logit=sister_logit,
        edge_context=edge_context,
    )
    match_t = match_t1 = None
    fork_output = None
    if want_fork:
        logits = out["logits"]
        birth_logits = out["birth"]
        match_t = out["match_t"]
        match_t1 = out["match_t1"]
        fork_output = out
    logits, birth_logits = out if model.no_parent else (out, None)
    edge = compute_batch_loss(
        logits,
        dev["target"],
        batch["mask_t"],
        batch["mask_t1"],
        support_mask=support_mask,
        birth_logits=birth_logits,
        birth_target=birth_target,
        kind="dual_nll",
        neg_weight=neg_weight,
        match_t=match_t,
        match_t1=match_t1,
        matched_t=None if "matched_t" not in batch else batch["matched_t"].to(device, non_blocking=True),
        matched_t1=None if "matched_t1" not in batch else batch["matched_t1"].to(device, non_blocking=True),
        **loss_kw,
    )
    if fork_output is None or parent_kind is None:
        return edge
    total = (
        edge
        + 1.0
        * config_loss(
            fork_output["config_logits"],
            fork_output["config_mask"],
            fork_output["config_kind"],
            fork_output["config_child1"],
            fork_output["config_child2"],
            parent_kind,
            parent_child1,
            parent_child2,
            parent_mask,
            **config_loss_kw,
        )
        + 1.0
        * child_config_loss(
            fork_output["config_logits"],
            fork_output["config_mask"],
            fork_output["config_child1"],
            fork_output["config_child2"],
            fork_output["null_logits"],
            child_parent,
            child_null,
            child_mask,
        )
    )
    return total


def train_epoch(
    model: UnetCellPoseEdgeTransformer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_kind: str = "ce",
    neg_weight: float = 1.0,
    ema: EMA | None = None,
    scheduler=None,
    **loss_kw,
) -> float:
    model.train()
    total, n = (0.0, 0)
    it = iter(loader)
    while True:
        batch = next(it, None)
        if batch is None:
            break
        loss = batch_loss(model, batch, device, "dual_nll", neg_weight, **loss_kw)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)
        total += float(loss.item())
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def eval_epoch(
    model: UnetCellPoseEdgeTransformer,
    loader: DataLoader,
    device: torch.device,
    loss_kind: str = "ce",
    neg_weight: float = 1.0,
    **loss_kw,
) -> float:
    model.eval()
    total, n = (0.0, 0)
    for batch in loader:
        total += float(batch_loss(model, batch, device, "dual_nll", neg_weight, **loss_kw).item())
        n += 1
    return total / max(n, 1)


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    """Per-step LR scheduler for *cfg*; ``None`` for the constant schedule."""
    kind = str("cosine")
    if kind not in LR_SCHEDULES:
        raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {kind!r}")
    if kind == "constant":
        return None
    total = max(int(10) * int(steps_per_epoch), 1)
    floor = float(0.01)
    if not 0.0 <= floor <= 1.0:
        raise ValueError(f"lr_min_ratio must be in [0, 1], got {floor}")

    def _cosine(step: int) -> float:
        x = min(step, total) / total
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * x))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine)


def cached_preflight_node_recall(
    cache_dir: Path | str, data_dir: Path | str, movies: list[str], *, max_match_distance: float, device
) -> float:
    """``preflight_node_recall_cache`` memoised on disk beside the frame cache."""
    key = hashlib.sha256(("\n".join(sorted(movies)) + f"|{max_match_distance}|{Path(data_dir)}").encode()).hexdigest()[
        :16
    ]
    path = Path(cache_dir) / f".preflight_{key}.json"
    if path.is_file():
        try:
            val = float(json.loads(path.read_text())["node_recall"])
            print(f"preflight: reusing {path.name}", flush=True)
            return val
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
    val = preflight_node_recall_cache(cache_dir, data_dir, movies, max_match_distance=max_match_distance, device=device)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(
            json.dumps({"node_recall": val, "n_movies": len(movies), "max_match_distance_um": max_match_distance})
            + "\n"
        )
        tmp.replace(path)
    except OSError:
        pass
    return val


def resolve_fork_kind_weight(requested, ds, movies: list[str]) -> float:
    """Return the kind-term weight: a number as given, or ``"metric"`` from the GT."""
    if requested is None:
        return 0.0
    if isinstance(requested, str) and requested.strip().lower() == "metric":
        from cell_tracking.linker.dataset import _gt_successor_map

        n_edges = n_div = 0
        for movie in movies:
            succ = _gt_successor_map(ds._read_gt(movie))
            n_edges += sum(len(v) for v in succ.values())
            n_div += sum(1 for v in succ.values() if len(v) >= 2)
        if n_div == 0:
            raise ValueError("fork_kind_weight='metric' needs at least one GT division")
        return 0.1 / n_div / (0.9 / n_edges)
    return float(requested)


def train(
    cache_dir: Path | str,
    data_dir: Path | str,
    out_dir: Path | str,
    movies: list[str],
    *,
    config: dict | None = None,
    device: str | torch.device = "cpu",
    val_movies: list[str] | None = None,
    val_fraction: float = 0.0,
    wandb_run=None,
    num_workers: int = 0,
) -> dict:
    """Train the edge head on cached frame pairs; returns final metrics dict."""
    cfg = {**DEFAULT_TRAIN_CONFIG, **(config or {})}
    dev = torch.device(device)
    out_dir = Path(out_dir)
    recall = cached_preflight_node_recall(cache_dir, data_dir, movies, max_match_distance=float(5.0), device=dev)
    print(f"preflight node_recall@{5.0}µm = {recall:.4f} ({len(movies)} movies)", flush=True)
    val_set: set[str] = set()
    if val_movies:
        val_set = set(val_movies)
        train_movies = [m for m in movies if m not in val_set]
    elif val_fraction > 0:
        n_val = max(1, int(len(movies) * val_fraction))
        val_set = set(movies[-n_val:])
        train_movies = movies[:-n_val]
    else:
        train_movies = list(movies)
    ds_train = FramePairDataset(
        cache_dir,
        data_dir,
        train_movies,
        max_match_distance=float(5.0),
        support_radius_um=float(30.0),
        support_k=int(16),
        fork_max_children=int(32),
        fork_negatives_per_source=int(16),
        gaps=[1, 2],
        gap_weights=[0.75, 0.25],
        gap_mode="append",
        seed=int(0),
        flow_k=int(20),
        oversample_divisions=int(8),
        fork_kind_unwarp=True,
        fork_gap_supervision=bool(True),
        soon_dir=cfg.get("soon_fork_dir"),
        intensity_dir=cfg.get("intensity_dir"),
        occupancy_dir=cfg.get("occupancy_dir"),
        occupancy_division_dir=cfg.get("occupancy_division_dir"),
    )
    cfg["fork_kind_weight_resolved"] = resolve_fork_kind_weight(0.0, ds_train, train_movies)
    loader = DataLoader(
        ds_train,
        batch_size=int(4),
        shuffle=True,
        collate_fn=collate_frame_pairs,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=dev.type == "cuda",
    )
    val_loader = None
    if val_set:
        ds_val = FramePairDataset(
            cache_dir,
            data_dir,
            sorted(val_set),
            max_match_distance=float(5.0),
            support_radius_um=float(30.0),
            support_k=int(16),
            fork_max_children=int(32),
            fork_negatives_per_source=int(16),
            flow_k=int(20),
            soon_dir=cfg.get("soon_fork_dir"),
            intensity_dir=cfg.get("intensity_dir"),
            occupancy_dir=cfg.get("occupancy_dir"),
            occupancy_division_dir=cfg.get("occupancy_division_dir"),
        )
        val_loader = DataLoader(
            ds_val,
            batch_size=int(4),
            shuffle=False,
            collate_fn=collate_frame_pairs,
            num_workers=num_workers,
            persistent_workers=False,
            pin_memory=dev.type == "cuda",
        )
    torch.manual_seed(int(0))
    model = build_model(cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(0.0001), weight_decay=float(0.01))
    best_loss = float("inf")
    best_epoch = 0
    history: list[dict] = []
    t0 = time.time()
    loss_kw = {
        "focal_gamma": float(0.0),
        "div_weight": float(1.0),
        "sib_weight": float(0.0),
        "sib_bounded": bool(False),
        "jaccard_weight": float(0.0),
        "fork_config_loss_weight": float(1.0),
        "fork_child_loss_weight": float(1.0),
        "fork_loss": str("marginal"),
        "fork_kind_focal_gamma": float(0.0),
        "fork_kind_weight": float(0.0),
        "fork_kind_unwarp": bool(True),
        "fork_kind_tolerance": bool(True),
        "fork_kind_label_smoothing": float(0.0),
        "fork_gap_supervision": bool(True),
        "struct_loss": bool(False),
        "struct_loss_solver": str("highs"),
        "thief_rows": bool(False),
    }
    ema = EMA(model, decay=float(0.9999), bias_correction=bool(True))
    scheduler = build_scheduler(optimizer, cfg, len(loader))
    neg_w = float(1.0)
    patience = int(0)
    for epoch in range(1, int(10) + 1):
        ds_train.resample(epoch)
        tr_loss = train_epoch(model, loader, optimizer, dev, "dual_nll", neg_w, ema=ema, scheduler=scheduler, **loss_kw)
        row = {"epoch": epoch, "train_loss": tr_loss, "lr": float(optimizer.param_groups[0]["lr"])}
        if val_loader is not None:
            val_kw = {**loss_kw, "fork_kind_label_smoothing": 0.0}
            if ema is not None:
                with ema.swapped(model):
                    row["val_loss"] = eval_epoch(model, val_loader, dev, "dual_nll", neg_w, **val_kw)
            else:
                row["val_loss"] = eval_epoch(model, val_loader, dev, "dual_nll", neg_w, **val_kw)
            metric = row["val_loss"]
        else:
            metric = tr_loss
        history.append(row)
        if wandb_run is not None:
            wandb_run.log(row, step=epoch)
        if ema is not None:
            with ema.swapped(model):
                save_checkpoint(out_dir, model, cfg, epoch=epoch, loss=metric)
        else:
            save_checkpoint(out_dir, model, cfg, epoch=epoch, loss=metric)
        if metric < best_loss:
            best_loss = metric
            best_epoch = epoch
            weights = ema.state_dict() if ema is not None else model.state_dict()
            torch.save({"epoch": epoch, "loss": metric, "model": weights}, out_dir / "edge_best.pt")
        msg = f"epoch {epoch}/{10} train_loss={tr_loss:.4f} lr={row['lr']:.2e}"
        if "val_loss" in row:
            msg += f" val_loss={row['val_loss']:.4f}"
        print(msg, flush=True)
    elapsed = time.time() - t0
    if wandb_run is not None:
        wandb_run.summary.update({"best_epoch": best_epoch, "best_val_loss": best_loss})
    print(f"done in {elapsed:.0f}s -> {out_dir / 'edge_best.pt'}", flush=True)
    return {"history": history, "best_loss": best_loss, "best_epoch": best_epoch, "node_recall_preflight": recall}
