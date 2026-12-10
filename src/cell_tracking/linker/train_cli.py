from cell_tracking.common.settings import fill_paths
from cell_tracking.common.logging import add_logging_argument, training_run
from cell_tracking.common.paths import package_root
import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import torch
from cell_tracking.linker.train import train
from cell_tracking.linker.cache import load_movie_list, list_cached_frames, read_frame_cache
from cell_tracking.common.splits import read_movies
from cell_tracking.linker.soon_cache import soon_frame_path
from cell_tracking.linker.intensity import intensity_frame_path
from cell_tracking.linker.occupancy import occupancy_frame_path

_RECIPE = {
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
    "selected_epoch": 9,
}


def preflight_inputs(cache_dir, data_dir, movies, soon_dir, intensity_dir, occupancy_dir, division_dir):
    """Require all held-out caches and sidecars before starting the trainer."""
    for movie in movies:
        if not (Path(data_dir) / f"{movie}.geff").is_dir():
            raise FileNotFoundError(f"missing saved annotation: {movie}")
        paths = list_cached_frames(cache_dir, movie)
        if not paths:
            raise FileNotFoundError(f"missing detection cache: {movie}")
        for path in paths:
            frame = int(read_frame_cache(path)["frame"])
            for side in (
                soon_frame_path(soon_dir, movie, frame),
                intensity_frame_path(intensity_dir, movie, frame),
                occupancy_frame_path(occupancy_dir, movie, frame),
                occupancy_frame_path(division_dir, movie, frame),
            ):
                if not side.is_file():
                    raise FileNotFoundError(side)


def cli():
    parser = argparse.ArgumentParser(description="Train one linker fold on held-out sidecars")
    parser.add_argument("--config", default="configs/edge.json")
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--soon-dir")
    parser.add_argument("--intensity-dir")
    parser.add_argument("--occupancy-dir")
    parser.add_argument("--division-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--num-workers", type=int, default=4)
    add_logging_argument(parser)
    args = parser.parse_args()
    fill_paths(args, data_dir="{WORK_DIR}/annotated_data", cache_dir="{WORK_DIR}/detection_cache/detections", soon_dir="{WORK_DIR}/sidecars/soon", intensity_dir="{WORK_DIR}/detection_cache/intensity", occupancy_dir="{WORK_DIR}/sidecars/occupancy", division_dir="{WORK_DIR}/sidecars/division", out_dir="{WORK_DIR}/edge/fold{fold}")
    config = Path(args.config).resolve()
    cfg = json.loads(config.read_text())
    if cfg != _RECIPE:
        raise ValueError("configuration differs from the packaged linker recipe")
    if not torch.cuda.is_available():
        raise RuntimeError("the reproduced linker recipe requires CUDA")
    root = package_root(config)
    movies = read_movies(root / "data/splits/movies_folds195.txt")
    val = load_movie_list(root / "data/splits" / f"fold{args.fold}_val.txt")
    preflight_inputs(
        args.cache_dir, args.data_dir, movies, args.soon_dir, args.intensity_dir, args.occupancy_dir, args.division_dir
    )
    cfg.update(
        soon_fork_dir=str(Path(args.soon_dir).resolve()),
        intensity_dir=str(Path(args.intensity_dir).resolve()),
        occupancy_dir=str(Path(args.occupancy_dir).resolve()),
        occupancy_division_dir=str(Path(args.division_dir).resolve()),
    )
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with training_run(args.wandb_project, f"linker-fold{args.fold}", output, cfg) as run:
        result = train(
            args.cache_dir,
            args.data_dir,
            args.out_dir,
            movies,
            config=cfg,
            device="cuda",
            val_movies=val,
            num_workers=args.num_workers,
            wandb_run=run,
        )
    output = Path(args.out_dir)
    source = output / f"edge_epoch{cfg['selected_epoch']:03d}.pt"
    if not source.is_file():
        raise FileNotFoundError(source)
    shutil.copyfile(source, output / "edge.pt")
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli()
