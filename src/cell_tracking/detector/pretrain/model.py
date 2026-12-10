import torch.nn as nn
from cell_tracking.detector.model import UNet3D

POOL_SCHEDULE = ((1, 2, 2), (1, 2, 2), (2, 2, 2))


class MAEUNet(UNet3D):
    """``UNet3D`` trunk + a 1-channel reconstruction head on d1"""

    def __init__(self, in_ch=1, base=24, pool_schedule=POOL_SCHEDULE, norm="batch", act="relu"):
        super().__init__(
            in_ch=in_ch, base=base, horizons=0, pool_schedule=pool_schedule, rep="flow", norm=norm, act=act
        )
        self.out_recon = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        d1, _, _, orig = self._trunk(x)
        z, y, xx = orig
        return self.out_recon(d1)[..., :z, :y, :xx]
