from cell_tracking.common.settings import fill_paths
from cell_tracking.common.logging import add_logging_argument, training_run
from cell_tracking.common.paths import package_root
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch
from cell_tracking.soon import trainer as soon

_COMMON = {
    "seed": 0,
    "epochs": 100,
    "batch": 16,
    "lr": 0.001,
    "weight_decay": 0.1,
    "warmup_epochs": 5,
    "warmup_start_factor": 0.01,
    "min_lr_ratio": 0.05,
    "ema_window_epochs": 2.0,
    "ema_bias_correction": False,
    "select_min_epoch": 10,
    "patience": 20,
    "label_smoothing": 0.1,
    "aux_w": 2.0,
    "zero_topk": 512,
    "crop_size": [16, 64, 64],
    "candidate_extent": [16, 48, 48],
    "context": 2,
    "window": 3,
    "xy_pool": 1,
    "neg_ratio": 10.0,
    "max_neg_frames": 400,
    "neg_pool": "all",
    "model": {
        "arch": "soon_stcausal",
        "encoder": "cnn",
        "base": 16,
        "feat_dim": 96,
        "in_ch": 4,
        "num_classes": 3,
        "pool_schedule": "mid",
        "layers": 4,
        "heads": 4,
        "bidirectional": True,
        "dropout": 0.2,
        "query_tag": True,
        "rope_base": 32.0,
        "swiglu": True,
        "aux_spheres": True,
        "aux_class_aware": True,
    },
    "augmentation": {
        "margin": [3, 16, 16],
        "rot90": True,
        "gaussian_jitter": [1.0, 2.0, 2.0],
        "intensity_noise": 0.05,
        "continuation_margin": [2.0, 5.0, 5.0],
        "stride_multi_prob": 0.3,
        "stride_multi_max_offset": 3,
        "stride_multi_interphase_only": True,
        "stride_cls": True,
        "teacher_supervised": True,
        "next_b_daughters_only": True,
        "rotate_deg": 45.0,
        "scale_range": [0.85, 1.15],
        "gamma_range": [0.7, 1.5],
        "blur_sigma": [0.5, 1.0],
        "lowres_range": [0.5, 1.0],
    },
    "samples_per_epoch": 6600,
}
_RECIPES = {
    "soon_teacher": {
        "sampler": "v1",
        "class_mix": [1, 1, 1],
        "st_registers": 0,
        "neg_stream": 6000,
        "neg_pool_cap": None,
        "amp": "bf16",
        "teacher_aug": False,
        "aug_affine_prob": 0.0,
        "aug_gamma_prob": 0.0,
        "aug_blur_prob": 0.0,
        "aug_lowres_prob": 0.0,
        "hard_neg_list": None,
        "expected_selected_epochs": [70, 38, 33, 56, 31],
    },
    "soon": {
        "sampler": "v2",
        "class_mix": [1.0, 1.0, 1.0, 1.0],
        "st_registers": 4,
        "neg_stream": 0,
        "neg_pool_cap": "2500",
        "amp": "fp16",
        "teacher_aug": True,
        "aug_affine_prob": 0.2,
        "aug_gamma_prob": 0.3,
        "aug_blur_prob": 0.2,
        "aug_lowres_prob": 0.25,
        "hard_neg_list": "data/hard_negatives/hard_neg.csv",
        "expected_selected_epochs": [44, 38, 33, 47, 33],
    },
}


def cli():
    parser = argparse.ArgumentParser(description="Train a soon teacher or the final soon model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--data-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--hard-neg-list")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--crop-workers", type=int)
    add_logging_argument(parser)
    args = parser.parse_args()
    _stage = Path(args.config).stem
    fill_paths(args, data_dir="{WORK_DIR}/annotated_data", out_dir="{WORK_DIR}/" + _stage + "/fold{fold}", cache_dir="{WORK_DIR}/" + _stage + "/fold{fold}/crops")
    config = Path(args.config).resolve()
    cfg = json.loads(config.read_text())
    root = package_root(config)
    default = "soon_teacher" if cfg["sampler"] == "v1" else "soon"
    expected = {**_COMMON, **_RECIPES[default]}
    active = {key: value for key, value in cfg.items() if key not in ("num_workers", "crop_workers")}
    if active != expected:
        raise ValueError("configuration differs from the packaged training recipe")
    if not torch.cuda.is_available():
        raise RuntimeError("the reproduced training recipe requires CUDA")
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    hard_neg = args.hard_neg_list or (cfg["hard_neg_list"] and str(root / cfg["hard_neg_list"]))
    if hard_neg and (not Path(hard_neg).is_file()):
        raise FileNotFoundError(hard_neg)
    runtime = argparse.Namespace(
        **{
            key: cfg[key]
            for key in (
                "sampler",
                "samples_per_epoch",
                "class_mix",
                "st_registers",
                "neg_stream",
                "neg_pool_cap",
                "amp",
                "teacher_aug",
                "aug_affine_prob",
                "aug_gamma_prob",
                "aug_blur_prob",
                "aug_lowres_prob",
                "epochs",
            )
        }
    )
    runtime.fold = args.fold
    runtime.data_dir = str(Path(args.data_dir).resolve())
    runtime.seg_dir = args.cache_dir or str(output / "cache")
    runtime.out = str(output / "last.pt")
    runtime.hard_neg_list = hard_neg
    runtime.num_workers = cfg["num_workers"] if args.num_workers is None else args.num_workers
    runtime.crop_workers = cfg["crop_workers"] if args.crop_workers is None else args.crop_workers
    soon.REPO_ROOT = root
    (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    torch.manual_seed(cfg["seed"])
    with training_run(args.wandb_project, f"{default}-fold{args.fold}", output, cfg) as run:
        soon._main_geff(runtime, "cuda", np.random.default_rng(cfg["seed"]), tuple(cfg["crop_size"]), wandb_run=run)


if __name__ == "__main__":
    cli()
