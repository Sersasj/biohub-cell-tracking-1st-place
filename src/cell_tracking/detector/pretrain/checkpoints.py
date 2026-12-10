from pathlib import Path
import torch
from cell_tracking.common.config import FLOW_SCALE
from cell_tracking.common.io import get_pool
from cell_tracking.detector.model import UNet3D
from cell_tracking.detector.pretrain.loss import is_unetcellpose_head


def detector_payload(model, n_train_frames, best_score=float("nan")):
    """Create a detector checkpoint with explicit architecture and decode metadata."""
    return {
        "state_dict": model.state_dict(),
        "arch": "plain",
        "base": 24,
        "trunk_norm": "batch",
        "trunk_act": "relu",
        "in_ch": 1,
        "in_offsets": [0],
        "context": 0,
        "pool": get_pool(),
        "out_ch": model.ch.out_ch,
        "rep": "flow",
        "n_rays": 0,
        "dist_unit": "um",
        "target_mode": "flow3d",
        "horizons": 0,
        "pool_schedule": list(model.pool_schedule),
        "decode_step_um": None,
        "sink_merge_um": 3.0,
        "decode_min_size": 100,
        "decode_niter": 200,
        "decode_unit_flow": False,
        "decode_quantile_exit": False,
        "flow_scale": FLOW_SCALE,
        "norm": "p50-p99.5",
        "prob_loss": "bce",
        "fg_thresh": 0.5,
        "monitor": "val_fitness",
        "best_score": float(best_score),
        "n_train_frames": int(n_train_frames),
    }


def export_mae_checkpoint(module, path, n_train_frames, epoch):
    """Export the reconstruction trunk with freshly initialised detector heads."""
    fresh = UNet3D(
        base=module.hparams.base,
        pool_schedule=module.model.pool_schedule,
        norm=module.hparams.norm,
        act=module.hparams.act,
    )
    src, dst = (module.model.state_dict(), fresh.state_dict())
    for key in dst:
        if is_unetcellpose_head(key):
            continue
        if key not in src or src[key].shape != dst[key].shape:
            raise RuntimeError(f"MAE trunk mismatch: {key}")
        dst[key] = src[key]
    extra = [
        key for key in src if key not in dst and (not is_unetcellpose_head(key)) and (not key.startswith("out_recon."))
    ]
    if extra:
        raise RuntimeError(f"unexpected MAE trunk parameters: {extra}")
    fresh.load_state_dict(dst, strict=True)
    payload = detector_payload(fresh, n_train_frames)
    payload.update(
        mae_epoch=int(epoch),
        mae_mask_percentage=float(module.hparams.mask_percentage),
        mae_block_size=list(module.hparams.block_size),
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload
