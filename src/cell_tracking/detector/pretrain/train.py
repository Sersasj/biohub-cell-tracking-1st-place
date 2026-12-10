from cell_tracking.common.settings import fill_paths
from cell_tracking.common.logging import add_logging_argument, lightning_loggers
from cell_tracking.common.splits import read_movies
from cell_tracking.common.paths import package_root
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import torch
import zarr
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from cell_tracking.detector.pretrain.trainer import MAEPretrain, _SetEpoch
from cell_tracking.detector.ema import EMACallback
from cell_tracking.detector.pretrain.checkpoints import export_mae_checkpoint
from cell_tracking.detector.pretrain.data import MAEVolumeDataset, discover_cube_frames
from cell_tracking.common.io import set_pool


def discover_frames(data_dir, movies):
    """Enumerate every image frame in the requested movies."""
    out = []
    for name in movies:
        path = Path(data_dir) / f"{name}.zarr"
        if not path.is_dir():
            raise FileNotFoundError(path)
        group = zarr.open_group(str(path), mode="r")
        key = "0" if "0" in group else next(iter(group.array_keys()))
        out.extend((name, t) for t in range(group[key].shape[0]))
    return out


class ExportCallback(pl.Callback):
    """Write fixed-epoch exports from EMA weights."""

    def __init__(self, output, epochs, n_train_frames, ema):
        self.output = Path(output)
        self.epochs = set(epochs)
        self.n_train_frames = n_train_frames
        self.ema = ema

    def export(self, module, epoch):
        backup = None
        if self.ema.shadow is not None:
            backup = {k: v.detach().clone() for k, v in module.state_dict().items()}
            module.load_state_dict(self.ema.shadow)
        try:
            export_mae_checkpoint(
                module,
                self.output / ("smoke.pt" if epoch == "smoke" else f"e{epoch}.pt"),
                self.n_train_frames,
                0 if epoch == "smoke" else epoch,
            )
        finally:
            if backup is not None:
                module.load_state_dict(backup)

    def on_train_epoch_end(self, trainer, module):
        epoch = int(trainer.current_epoch) + 1
        if epoch in self.epochs:
            self.export(module, epoch)


def cli():
    parser = argparse.ArgumentParser(description="Pretrain the detector by masked reconstruction")
    parser.add_argument("--config", default="configs/mae.json")
    parser.add_argument("--data-dir")
    parser.add_argument("--external-cubes")
    parser.add_argument("--out-dir")
    parser.add_argument("--resume")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-steps", type=int, default=-1)
    add_logging_argument(parser)
    args = parser.parse_args()
    fill_paths(args, data_dir="{RAW_DATA_DIR}", external_cubes="{WORK_DIR}/mae_cubes", out_dir="{WORK_DIR}/mae")
    config_path = Path(args.config).resolve()
    cfg = json.loads(config_path.read_text())
    package = package_root(config_path)
    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_float32_matmul_precision("high")
    set_pool(cfg["pool"])
    val_movies = read_movies(package / cfg["val_movies_file"])
    train_movies = [name for name in read_movies(package / cfg["train_movies_file"]) if name not in set(val_movies)]
    train_samples = discover_frames(args.data_dir, train_movies)
    val_samples = discover_frames(args.data_dir, val_movies)
    external_samples = discover_cube_frames(args.external_cubes)
    if (
        len(external_samples) != cfg["external_frames"]
        or len({n for n, _ in external_samples}) != cfg["external_movies"]
    ):
        raise ValueError("expected exactly 150 external movies and 1500 MAE cubes")
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset_kw = dict(seed=cfg["seed"], patch=cfg["patch"], cache_frames=cfg["cache_frames"])
    train_ds = MAEVolumeDataset(
        args.data_dir, train_samples, train=True, frame_cache_dir=output / "frame_cache", **dataset_kw
    )
    val_ds = MAEVolumeDataset(
        args.data_dir, val_samples, train=False, frame_cache_dir=output / "frame_cache", **dataset_kw
    )
    extra_ds = MAEVolumeDataset(
        args.data_dir, external_samples, train=True, frame_cache_dir=args.external_cubes, **dataset_kw
    )
    train_ds = torch.utils.data.ConcatDataset([train_ds, extra_ds])
    workers = cfg["num_workers"] if args.num_workers is None else args.num_workers
    dl_kw = dict(num_workers=workers, persistent_workers=workers > 0, pin_memory=True)
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_dl = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg["batch"], shuffle=True, drop_last=False, generator=generator, **dl_kw
    )
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=cfg["batch"], shuffle=False, **dl_kw)
    module = MAEPretrain(
        **{k: cfg[k] for k in ("base", "lr", "pool_schedule", "mask_percentage", "block_size", "norm", "act")}
    )
    ema = EMACallback(cfg["ema_decay"])
    exporter = ExportCallback(output, cfg["export_epochs"], len(train_samples), ema)
    checkpoint = ModelCheckpoint(dirpath=output, monitor=None, save_top_k=0, save_last=True, every_n_epochs=1)
    trainer = pl.Trainer(
        max_epochs=cfg["epochs"],
        max_steps=args.max_steps,
        accelerator="auto",
        devices=1,
        precision=cfg["precision"],
        logger=lightning_loggers(output, args.wandb_project, "detector-mae"),
        callbacks=[ema, checkpoint, _SetEpoch(), exporter],
        log_every_n_steps=10,
    )
    trainer.fit(module, train_dl, val_dl, ckpt_path=args.resume)
    if args.max_steps > 0:
        exporter.export(module, "smoke")
