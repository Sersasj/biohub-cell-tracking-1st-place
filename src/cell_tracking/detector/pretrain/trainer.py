import torch
import pytorch_lightning as pl
from cell_tracking.common.config import parse_pool_schedule
from cell_tracking.detector.pretrain.model import MAEUNet
from cell_tracking.detector.pretrain.loss import blocky_mask, masked_mse, is_unetcellpose_head

DEFAULT_BLOCK_SIZE = (2, 4, 4)
DEFAULT_MASK_PERCENTAGE = 0.5
_VAL_MASK_SEED = 20250821


class _SetEpoch(pl.Callback):
    """Push the epoch index into the dataset so D4 draws vary across epochs under persistent workers."""

    def on_train_epoch_start(self, trainer, pl_module):
        dl = getattr(trainer, "train_dataloader", None)
        ds = getattr(dl, "dataset", None)
        if ds is None and dl is not None:
            flattened = getattr(dl, "flattened", None)
            if flattened:
                ds = getattr(flattened[0], "dataset", None)
        if hasattr(ds, "epoch"):
            ds.epoch = int(trainer.current_epoch)


class MAEPretrain(pl.LightningModule):
    def __init__(
        self,
        base=24,
        lr=0.001,
        pool_schedule="1,2,2;1,2,2;2,2,2",
        mask_percentage=DEFAULT_MASK_PERCENTAGE,
        block_size=DEFAULT_BLOCK_SIZE,
        norm="batch",
        act="relu",
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = MAEUNet(base=base, pool_schedule=parse_pool_schedule(pool_schedule), norm=norm, act=act)

    def _mask(self, data, generator=None):
        B = data.shape[0]
        spatial = tuple(int(s) for s in data.shape[-3:])
        return blocky_mask(
            B,
            spatial,
            block_size=self.hparams.block_size,
            mask_percentage=self.hparams.mask_percentage,
            generator=generator,
        ).to(device=data.device, dtype=data.dtype)

    def _step(self, data, generator=None):
        visible = self._mask(data, generator=generator)
        pred = self.model(data * visible)
        return masked_mse(pred, data, visible)

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log("train_recon_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch.shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        gen = torch.Generator().manual_seed(_VAL_MASK_SEED + int(batch_idx))
        loss = self._step(batch, generator=gen)
        self.log("val_recon_loss", loss, on_epoch=True, prog_bar=True, batch_size=batch.shape[0])
        return loss

    def configure_optimizers(self):
        params = [p for n, p in self.model.named_parameters() if not is_unetcellpose_head(n)]
        opt = torch.optim.Adam(params, lr=self.hparams.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.trainer.max_epochs)
        return {"optimizer": opt, "lr_scheduler": sched}
