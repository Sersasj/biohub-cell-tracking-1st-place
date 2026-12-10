from cell_tracking.common.settings import fill_paths
from cell_tracking.common.logging import add_logging_argument, lightning_loggers
from cell_tracking.common.paths import package_root
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import torch
import zarr
import pytorch_lightning as pl
from geff import GeffMetadata
from pytorch_lightning.callbacks import ModelCheckpoint
from cell_tracking.detector.trainer import UnetCellPose
from cell_tracking.detector.ema import EMACallback
from cell_tracking.common.splits import read_movies
from cell_tracking.detector.data import SegFlowDataset, discover_movies
from cell_tracking.common.io import set_pool


def read_samples(path):
    """Read fixed validation frames."""
    out = set()
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            name, t = line.split()
            out.add((name, int(t)))
    if not out:
        raise ValueError(f"empty frame list: {path}")
    return out


def split_samples(movies, held_out, allowed, val_frames):
    """Preserve the original sorted movie/frame order and fixed folds."""
    missing = set(held_out) - set(movies)
    if missing:
        raise FileNotFoundError(f"validation masks missing for {sorted(missing)}")
    all_samples = [(name, t) for name in sorted(movies) for t in movies[name]]
    train = [(name, t) for name, t in all_samples if name not in held_out and name in allowed]
    val = [(name, t) for name, t in all_samples if name in held_out and (name, t) in val_frames]
    if not train or not val:
        raise ValueError("empty detector training or validation split")
    return (train, val)


def expected_nodes(data_dir, val_samples):
    """Read expected per-frame node counts from the supplied competition GEFF."""
    out = {}
    for name in sorted({name for name, _ in val_samples}):
        path = Path(data_dir) / f"{name}.geff"
        if not path.is_dir():
            raise FileNotFoundError(path)
        metadata = GeffMetadata.read(path)
        count = (metadata.extra or {}).get("estimated_number_of_nodes")
        group = zarr.open_group(str(Path(data_dir) / f"{name}.zarr"), mode="r")
        key = "0" if "0" in group else next(iter(group.array_keys()))
        frames = group[key].shape[0]
        if count is None or frames <= 0:
            raise ValueError(f"missing node count or image frames for {name}")
        out[name] = float(count) / frames
    return out


def load_mae_init(module, path):
    """Reject an initial checkpoint with missing or incompatible recipe metadata."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "arch": "plain",
        "base": 24,
        "in_ch": 1,
        "in_offsets": [0],
        "context": 0,
        "pool": 2,
        "horizons": 0,
        "rep": "flow",
        "trunk_norm": "batch",
        "trunk_act": "relu",
    }
    for key, value in expected.items():
        if key not in checkpoint or checkpoint[key] != value:
            raise ValueError(f"{path}: expected {key}={value!r}, got {checkpoint.get(key)!r}")
    schedule = tuple(tuple(x) for x in checkpoint["pool_schedule"])
    if schedule != module.model.pool_schedule:
        raise ValueError(f"{path}: incompatible pooling schedule {schedule}")
    module.model.load_state_dict(checkpoint["state_dict"], strict=True)


class ExportSelected(pl.Callback):
    """Save the selected zero-based epoch from the EMA validation state."""

    def __init__(self, output, epoch, fold):
        self.output = Path(output)
        self.epoch = int(epoch)
        self.fold = int(fold)

    def on_validation_end(self, trainer, module):
        if not trainer.sanity_checking and trainer.current_epoch == self.epoch:
            trainer.save_checkpoint(self.output / f"det_fold{self.fold}.ckpt")


def cli():
    parser = argparse.ArgumentParser(description="Train one detector fold")
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--data-dir")
    parser.add_argument("--seg-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--resume")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-steps", type=int, default=-1)
    add_logging_argument(parser)
    args = parser.parse_args()
    _round = "round1" if "round1" in Path(args.config).name else "round2"
    fill_paths(args, data_dir="{RAW_DATA_DIR}" if _round == "round1" else "{COMBINED_DATA_DIR}", seg_dir="{WORK_DIR}/labels_" + _round, out_dir="{WORK_DIR}/" + ("round1" if _round == "round1" else "detectors") + "/fold{fold}", init_checkpoint="{WORK_DIR}/mae/e30.pt")
    path = Path(args.config).resolve()
    cfg = json.loads(path.read_text())
    expected_model = {
        "arch": "plain",
        "base": 24,
        "pool_schedule": "1,2,2;1,2,2;2,2,2",
        "norm": "batch",
        "act": "relu",
        "horizons": 0,
        "context": 0,
        "representation": "flow",
        "deep_supervision": True,
    }
    expected_loss = {"probability": "bce", "flow_scale": 5.0, "ignore_radius_um": 6.0}
    if cfg["model"] != expected_model or cfg["loss"] != expected_loss:
        raise ValueError("detector model or loss differs from the packaged recipe")
    package = package_root(path)
    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_float32_matmul_precision("high")
    set_pool(cfg["pool"])
    fold = args.fold
    held_out = set(read_movies(package / f"data/splits/fold{fold}_val.txt"))
    allowed = set(read_movies(package / cfg["train_movies_file"]))
    val_frames = read_samples(package / f"data/splits/fold{fold}_valframes_n10.txt")
    movies = discover_movies(args.seg_dir, args.data_dir)
    from cell_tracking.common.splits import TEST4

    required_movies = allowed - TEST4
    for name in sorted(required_movies):
        if not (Path(args.data_dir) / f"{name}.zarr").is_dir():
            raise FileNotFoundError(f"missing detector training movie: {name}")
        if name not in movies:
            raise FileNotFoundError(f"missing detector supervision: {name}")
    train_samples, val_samples = split_samples(movies, held_out, allowed, val_frames)
    expected = expected_nodes(args.data_dir, val_samples)
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    ds_kw = dict(
        seed=cfg["seed"],
        cache_frames=cfg["cache_frames"][fold],
        frame_cache_dir=False,
        neg_cache_dir=output / "negative_cache",
    )
    train_ds = SegFlowDataset(
        args.seg_dir, args.data_dir, train_samples, train=True, aug=cfg["augmentation"], ttd_targets=False, **ds_kw
    )
    val_ds = SegFlowDataset(args.seg_dir, args.data_dir, val_samples, train=False, ttd_targets=True, **ds_kw)
    module = UnetCellPose(lr=cfg["lr"], warmup_epochs=cfg["warmup_epochs"], val_expected=expected)
    module.set_val_samples(val_samples)
    load_mae_init(module, args.init_checkpoint or package / cfg["init_checkpoint"])
    workers = cfg["num_workers"] if args.num_workers is None else args.num_workers
    dl_kw = dict(num_workers=workers, persistent_workers=workers > 0)
    if workers > 0:
        dl_kw["prefetch_factor"] = cfg["prefetch_factor"]
    train_dl = torch.utils.data.DataLoader(
        train_ds,
        batch_size=cfg["batch"],
        shuffle=True,
        drop_last=False,
        pin_memory=True,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        **dl_kw,
    )
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False, **dl_kw)
    checkpoint = ModelCheckpoint(
        dirpath=output, filename="epoch{epoch:02d}", monitor="val_fitness", mode="max", save_top_k=-1, save_last=True
    )
    callbacks = [EMACallback(cfg["ema_decay"]), checkpoint, ExportSelected(output, cfg["selected_epochs"][fold], fold)]
    trainer = pl.Trainer(
        max_epochs=cfg["epochs"][fold],
        max_steps=args.max_steps,
        accelerator="auto",
        devices=1,
        precision=cfg["precision"],
        logger=lightning_loggers(output, args.wandb_project, f"detector-fold{args.fold}"),
        callbacks=callbacks,
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=1,
        limit_val_batches=cfg["limit_val_frames"][fold] or 1.0,
    )
    trainer.fit(module, train_dl, val_dl, ckpt_path=args.resume)
    if args.max_steps > 0:
        trainer.save_checkpoint(output / "smoke.ckpt")
