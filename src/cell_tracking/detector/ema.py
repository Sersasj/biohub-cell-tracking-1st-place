import torch
import pytorch_lightning as pl


class EMACallback(pl.Callback):
    """EMA of weights (params + buffers). Validation/checkpointing run on the EMA shadow;"""

    def __init__(self, decay=0.999):
        self.decay = decay
        self.shadow = None
        self._backup = None

    def on_fit_start(self, trainer, pl_module):
        if self.shadow is None:
            self.shadow = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        with torch.no_grad():
            msd = pl_module.state_dict()
            for k, v in self.shadow.items():
                new_v = msd[k].detach()
                if v.is_floating_point():
                    v.mul_(self.decay).add_(new_v, alpha=1 - self.decay)
                else:
                    v.copy_(new_v)

    def on_validation_epoch_start(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self._backup = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}
        pl_module.load_state_dict(self.shadow)

    def on_train_epoch_start(self, trainer, pl_module):
        if self._backup is not None:
            pl_module.load_state_dict(self._backup)
            self._backup = None
