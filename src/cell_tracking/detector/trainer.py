import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from cell_tracking.common.config import Channels, FLOW_SCALE
from cell_tracking.detector.model import UNet3D
from cell_tracking.detector.decode import flow_follow_decode
from cell_tracking.common.detection_metrics import centroids_um, detection_prf, instance_ious
from cell_tracking.detector.targets import confident_background, foreground_valid_mask, masks_to_flows_3d

WARMUP_START_FACTOR = 0.01


def center_frame_index(in_offsets):
    """Index of offset 0 in the input window (the supervised center frame)."""
    return list(in_offsets).index(0)


def _bg_dilate_scalar(hparams):
    """The `bg_dilate` hparam as an int, or None to defer to ``config.BG_DILATE``."""
    d = hparams.get("bg_dilate")
    return None if isinstance(d, dict) else d


class UnetCellPose(pl.LightningModule):
    def __init__(self, lr=0.001, warmup_epochs=3, val_expected=None):
        super().__init__()
        self.save_hyperparameters()
        self.hparams.update(
            base=24,
            pool=2,
            arch="plain",
            rep="flow",
            n_rays=96,
            horizons=0,
            context=0,
            in_offsets=[0],
            norm="batch",
            act="relu",
            pool_schedule="1,2,2;1,2,2;2,2,2",
        )
        self.ch = Channels(0, rep="flow", n_rays=96)
        self.hparams.update(
            fg_thresh=0.5,
            decode_step_um=None,
            sink_merge_um=3.0,
            decode_min_size=100,
            decode_niter=200,
            decode_unit_flow=False,
            decode_quantile_exit=False,
        )
        self.in_offsets = (0,)
        self.model = UNet3D(
            in_ch=1,
            base=24,
            horizons=0,
            pool_schedule=((1, 2, 2), (1, 2, 2), (2, 2, 2)),
            rep="flow",
            n_rays=96,
            norm="batch",
            act="relu",
        )
        self._val = []
        self._val_exp = []
        self._val_samples = None

    def set_val_samples(self, samples):
        """Record the val split's sample order so `val_node_ratio` can find each frame's movie."""
        self._val_samples = [(str(n), int(t)) for n, t in samples]

    def _decode(self, pred):
        """flow_follow_decode with this module's decode hparams (single source of truth so"""
        ch = self.ch
        return flow_follow_decode(
            pred[ch.flow],
            pred[ch.prob],
            fg_thresh=0.5,
            step_um=None,
            sink_merge_um=3.0,
            min_size=100,
            niter=200,
            flow_scale=FLOW_SCALE,
            unit_flow=False,
            quantile_exit=False,
        )

    def _inst_prob_loss(self, pred, inst_tgt, fg_tgt, valid=None, ch=None):
        """(instance-representation loss, prob loss), dispatched on `ch.rep`."""
        ch = self.ch if ch is None else ch
        return self._flow_prob_loss(pred, inst_tgt, fg_tgt, valid, ch=ch)

    def _aux_inst_target(self, inst_tgt, sp, ch=None):
        """Downsample the instance-representation target to a deep-supervision aux grid `sp`."""
        ch = self.ch if ch is None else ch
        t = F.adaptive_avg_pool3d(inst_tgt, sp)
        v = t[:, :3]
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-06)
        t = v
        return t

    def _flow_prob_loss(self, pred, flow_tgt, fg_tgt, valid=None, ch=None):
        """Channels routed through `ch` (defaults to self.ch), never hardcoded integers: at"""
        ch = self.ch if ch is None else ch
        pf, pp = (pred[:, ch.flow], pred[:, ch.prob : ch.prob + 1])
        mask = (fg_tgt > 0.5).float()
        diff = (pf - flow_tgt * FLOW_SCALE) ** 2 * mask
        flow_loss = diff.sum() / (mask.sum() * 3 + 1e-06)
        return (flow_loss, self._prob_loss(pp, fg_tgt, valid))

    def _prob_loss(self, pp, fg_tgt, valid=None):
        """Compute object-probability loss."""
        per_vox = F.binary_cross_entropy_with_logits(pp, fg_tgt, reduction="none")
        if valid is not None:
            pos_w = fg_tgt * valid
            neg_w = (1.0 - fg_tgt) * valid
            ce_pos = (per_vox * pos_w).sum() / (pos_w.sum() + 1e-06)
            ce_neg = (per_vox * neg_w).sum() / (neg_w.sum() + 1e-06)
            ce_loss = 0.5 * (ce_pos + ce_neg)
        else:
            ce_loss = per_vox.mean()
        prob_loss = ce_loss
        return prob_loss

    def training_step(self, batch, _):
        if len(batch) != 7:
            raise ValueError("expected seven detector training tensors")
        x, inst_tgt, fg_tgt, valid_tgt, ttd_tgt, observed, censored = batch
        main, auxes = self.model.forward_with_aux(x)
        fl, pl_ = self._inst_prob_loss(main, inst_tgt, fg_tgt, valid_tgt, ch=self.ch)
        tot = fl + pl_
        tw = 1.0
        aux_ch = self.ch.aux()
        for i, aux in enumerate(auxes):
            sp = aux.shape[2:]
            ft = self._aux_inst_target(inst_tgt, sp, ch=self.ch)
            gt = F.adaptive_avg_pool3d(fg_tgt, sp)
            vt = F.adaptive_avg_pool3d(valid_tgt, sp)
            afl, apl = self._inst_prob_loss(aux, ft, gt, vt, ch=aux_ch)
            w = 0.5 * 0.5**i
            tot = tot + w * (afl + apl)
            tw += w
        fl_log, pl_log = (fl, pl_)
        loss = tot / tw
        self.log("train_loss", loss, prog_bar=True, batch_size=x.shape[0])
        self.log("train_flow_loss", fl_log, batch_size=x.shape[0])
        self.log("train_prob_loss", pl_log, batch_size=x.shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        if len(batch) != 6:
            raise ValueError("expected six detector validation tensors")
        x, gt_lbl, ttd_tgt, observed, censored = batch[:5]
        manual_bg = batch[-1] if len(batch) in (6, 8) else None
        pred_t = self.model(x)
        gt = gt_lbl[0].cpu().numpy()
        img = x[0, center_frame_index(self.in_offsets)].detach().cpu().numpy()
        flow_np, fg_np = masks_to_flows_3d(gt)
        valid_np = foreground_valid_mask(
            gt,
            manual_bg=None if manual_bg is None else manual_bg[0].cpu().numpy().astype(bool),
            bg=confident_background(img, dilate=_bg_dilate_scalar(self.hparams), otsu_classes=None),
        )
        device = pred_t.device
        inst_tgt = torch.from_numpy(flow_np.copy()).unsqueeze(0).to(device=device, dtype=pred_t.dtype)
        fg_tgt = torch.from_numpy(fg_np[None].copy()).unsqueeze(0).to(device=device, dtype=pred_t.dtype)
        valid_tgt = (
            torch.from_numpy(valid_np[None].astype(np.float32)).unsqueeze(0).to(device=device, dtype=pred_t.dtype)
        )
        fl_log, pl_log = self._inst_prob_loss(pred_t, inst_tgt, fg_tgt, valid_tgt, ch=self.ch)
        loss = fl_log + pl_log
        self.log("val_loss", loss, batch_size=x.shape[0])
        self.log("val_flow_loss", fl_log, batch_size=x.shape[0])
        self.log("val_prob_loss", pl_log, batch_size=x.shape[0])
        pred = pred_t[0].float().cpu().numpy()
        dec = self._decode(pred)
        gt_um = centroids_um(gt)
        _, r, _ = detection_prf(centroids_um(dec), gt_um, 5.0)
        n_gt = len(gt_um)
        n_tp = r * n_gt
        iou_sum = float(instance_ious(dec, gt).sum())
        ninst = int((np.unique(dec) > 0).sum())
        self._val.append((n_tp, n_gt, iou_sum, ninst))
        exp = None
        if self._val_samples is not None and self.hparams.val_expected:
            if batch_idx >= len(self._val_samples):
                raise RuntimeError(
                    f"validation_step batch_idx {batch_idx} past the recorded val split ({len(self._val_samples)}); the val DataLoader must stay batch_size=1, shuffle=False or frames get attributed to the wrong movie"
                )
            exp = self.hparams.val_expected.get(self._val_samples[batch_idx][0])
        self._val_exp.append(exp)

    def on_validation_epoch_end(self):
        if not self._val:
            return
        v = np.asarray(self._val, dtype=np.float64)
        n_gt_total = v[:, 1].sum()
        rec = float(v[:, 0].sum() / n_gt_total) if n_gt_total else 0.0
        iou = float(v[:, 2].sum() / n_gt_total) if n_gt_total else 0.0
        self.log("val_recall", rec, prog_bar=True)
        self.log("val_iou", iou, prog_bar=True)
        exp = [e for e in self._val_exp if e]
        if len(exp) == len(self._val) and exp:
            ratio = float(v[:, 3].sum() / float(sum(exp)) - 1.0)
            self.log("val_fitness", rec * min(1.0, 1.0 - 0.1 * ratio), prog_bar=True)
        self._val = []
        self._val_exp = []

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=self.hparams.lr)
        total = int(self.trainer.max_epochs)
        warm = int(self.hparams.get("warmup_epochs", 0) or 0)
        if warm <= 0:
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
            return {"optimizer": opt, "lr_scheduler": sched}
        if warm >= total:
            raise SystemExit(f"--warmup-epochs {warm} must be < --epochs {total}")
        warmup = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=WARMUP_START_FACTOR, end_factor=1.0, total_iters=warm
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[warm])
        print(
            f"lr schedule: linear warmup {WARMUP_START_FACTOR:g}x -> 1x over {warm} epoch(s), then cosine over {total - warm}",
            flush=True,
        )
        return {"optimizer": opt, "lr_scheduler": sched}
