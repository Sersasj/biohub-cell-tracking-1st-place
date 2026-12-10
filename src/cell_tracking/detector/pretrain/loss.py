import numpy as np
import torch

DEFAULT_BLOCK_SIZE = (2, 4, 4)
DEFAULT_MASK_PERCENTAGE = 0.5
DETECTOR_HEAD_PREFIXES = (
    "out_flow.",
    "out_dist.",
    "out_track.",
    "out_prob.",
    "out_ttd.",
    "out_contact.",
    "aux2.",
    "aux3.",
)


def is_unetcellpose_head(name: str) -> bool:
    """True for a ``UNet3D`` output-head parameter (not the MAE recon head, not the trunk)."""
    return name.startswith(DETECTOR_HEAD_PREFIXES)


def blocky_mask(
    batch_size, spatial, block_size=DEFAULT_BLOCK_SIZE, mask_percentage=DEFAULT_MASK_PERCENTAGE, generator=None
):
    """nnSSL ``create_blocky_mask`` + ``repeat_interleave``, anisotropic ``block_size``."""
    z, y, x = (int(s) for s in spatial)
    bz, by, bx = (int(b) for b in block_size)
    if min(bz, by, bx) < 1:
        raise ValueError(f"block_size must be >= 1 per axis, got {block_size}")
    small = (max(z // bz, 1), max(y // by, 1), max(x // bx, 1))
    n_blocks = int(np.prod(small))
    n_masked = int(mask_percentage * n_blocks)
    masks = []
    for _ in range(int(batch_size)):
        flat = torch.ones(n_blocks, dtype=torch.float32)
        if n_masked > 0:
            perm = torch.randperm(n_blocks, generator=generator)[:n_masked]
            flat[perm] = 0
        small_mask = flat.reshape(small)
        full = small_mask.repeat_interleave(bz, dim=0).repeat_interleave(by, dim=1).repeat_interleave(bx, dim=2)
        cz, cy, cx = (min(full.shape[0], z), min(full.shape[1], y), min(full.shape[2], x))
        canvas = torch.ones(z, y, x, dtype=torch.float32)
        canvas[:cz, :cy, :cx] = full[:cz, :cy, :cx]
        masks.append(canvas)
    return torch.stack(masks)[:, None, ...]


def masked_mse(pred, target, visible):
    """MSE over masked voxels only (``visible == 0``). Unmasked voxels contribute exactly 0."""
    inv = 1.0 - visible
    denom = inv.sum().clamp_min(1.0)
    return ((pred - target) ** 2 * inv).sum() / denom
