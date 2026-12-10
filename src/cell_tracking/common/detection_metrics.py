"""Detection / segmentation metrics."""

import numpy as np
from cell_tracking.common.io import pooled_voxel_um


def centroids_vox(labels):
    """Voxel-space centroids (pooled-voxel units) of each nonzero instance, shape (k,3), ordered by ascending label id."""
    vox = np.argwhere(labels > 0)
    if len(vox) == 0:
        return np.zeros((0, 3))
    labs = labels[vox[:, 0], vox[:, 1], vox[:, 2]]
    _, inv = np.unique(labs, return_inverse=True)
    inv = inv.reshape(-1)
    counts = np.bincount(inv)
    sums = np.stack([np.bincount(inv, weights=vox[:, k]) for k in range(3)], axis=1)
    return sums / counts[:, None]


def centroids_um(labels):
    """Physical-µm centroids of each nonzero instance, shape (k,3) ordered by label id."""
    return centroids_vox(labels) * pooled_voxel_um()


def instance_mean_prob(labels, prob_logit):
    """(ids, mean(sigmoid(logit)) per instance) -- the ranking the shipped stack prunes on."""
    n = int(labels.max()) + 1 if labels.size else 1
    flat = labels.ravel()
    cnt = np.bincount(flat, minlength=n)
    ids = np.nonzero(cnt)[0]
    ids = ids[ids > 0]
    if len(ids) == 0:
        return (ids, np.zeros(0, np.float64))
    p = 1.0 / (1.0 + np.exp(-np.asarray(prob_logit, dtype=np.float64)))
    tot = np.bincount(flat, weights=p.ravel(), minlength=n)
    return (ids, tot[ids] / cnt[ids])


def detection_prf(pred_um, gt_um, tol_um):
    """Greedy-optimal (Hungarian) centroid match within tol_um -> (precision, recall, f1)."""
    from scipy.optimize import linear_sum_assignment

    npred, ngt = (len(pred_um), len(gt_um))
    if ngt == 0 and npred == 0:
        return (1.0, 1.0, 1.0)
    if ngt == 0 or npred == 0:
        return (0.0, 0.0, 0.0)
    d = np.linalg.norm(pred_um[:, None, :] - gt_um[None, :, :], axis=-1)
    ri, ci = linear_sum_assignment(d)
    tp = int((d[ri, ci] <= tol_um).sum())
    prec = tp / npred
    rec = tp / ngt
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return (prec, rec, f1)


def instance_ious(pred, gt):
    """Best IoU with any predicted instance, one entry per GT instance (0 if unmatched)."""
    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids > 0]
    ious = []
    for g in gt_ids:
        gm = gt == g
        overlap = pred[gm]
        cand = np.unique(overlap)
        cand = cand[cand > 0]
        best = 0.0
        for c in cand:
            pm = pred == c
            inter = int((gm & pm).sum())
            union = int((gm | pm).sum())
            best = max(best, inter / union if union else 0.0)
        ious.append(best)
    return np.asarray(ious, dtype=np.float64)


