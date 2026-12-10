from __future__ import annotations
import numpy as np


def _map_component_hits(pred_map, tgt_map, tau=0.5, neighborhood=3):
    """``(hits, n_gt, n_pred)``: GT connected-component CoMs recalled if max pred in a 3³ > tau."""
    from scipy import ndimage as ndi

    pred_map = np.asarray(pred_map)
    tgt_map = np.asarray(tgt_map)
    half = int(neighborhood) // 2
    lab, n_gt = ndi.label(tgt_map > 0.5)
    hits = 0
    for i in range(1, int(n_gt) + 1):
        com = ndi.center_of_mass(tgt_map, lab, i)
        if any(np.isnan(com)):
            continue
        z, yy, x = (int(round(float(v))) for v in com)
        z0, z1 = (max(0, z - half), min(pred_map.shape[0], z + half + 1))
        y0, y1 = (max(0, yy - half), min(pred_map.shape[1], yy + half + 1))
        x0, x1 = (max(0, x - half), min(pred_map.shape[2], x + half + 1))
        if float(pred_map[z0:z1, y0:y1, x0:x1].max()) > float(tau):
            hits += 1
    n_pred = int(ndi.label(pred_map > float(tau))[1])
    return (int(hits), int(n_gt), n_pred)


def aux_recall(pred_prob, target, frame_mask, neighborhood=3):
    """GT connected-component centroid hit rate: max pred in a 3³ around the CoM > 0.5."""
    pred = np.asarray(pred_prob)
    tgt = np.asarray(target)
    mask = np.asarray(frame_mask)
    hits = total = 0
    for b in range(pred.shape[0]):
        for c in range(pred.shape[1]):
            if float(mask[b, c]) <= 0.5:
                continue
            h, n, _ = _map_component_hits(pred[b, c], tgt[b, c], tau=0.5, neighborhood=neighborhood)
            hits += h
            total += n
    if total == 0:
        return float("nan")
    return float(hits) / float(total)




