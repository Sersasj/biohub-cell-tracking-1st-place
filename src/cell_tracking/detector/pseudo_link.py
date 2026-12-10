import numpy as np
from cell_tracking.common.config import SCALE
from cell_tracking.common.tracks import TrackGraph


def link_twopass(
    frames, tight_um: float = 6.0, loose_um: float = 8.0, vel_blend: float = 0.5, net_vel=None, net_blend: float = 0.0
):
    """Link persistent pseudo-label centroids with two Hungarian passes."""
    from scipy.optimize import linear_sum_assignment

    scale = np.asarray(SCALE)
    node_ids = []
    node_t = []
    node_z = []
    node_y = []
    node_x = []
    frame_ids = []
    nid = 1
    for t, coords in enumerate(frames):
        ids = []
        for z, y, x in coords:
            node_ids.append(nid)
            node_t.append(t)
            node_z.append(z)
            node_y.append(y)
            node_x.append(x)
            ids.append(nid)
            nid += 1
        frame_ids.append(ids)

    def _hun(P, C, pred, pi, ci, gate):
        if len(pi) == 0 or len(ci) == 0:
            return []
        BIG = 1000000000.0
        draw = np.sqrt(((P[pi][:, None] - C[ci][None]) ** 2).sum(2))
        d = np.sqrt(((pred[pi][:, None] - C[ci][None]) ** 2).sum(2))
        cost = np.where(draw > gate, BIG, d)
        ri, rc = linear_sum_assignment(cost)
        return [(int(pi[r]), int(ci[c])) for r, c in zip(ri, rc) if cost[r, c] < BIG]

    edges = []
    prev_xyz = np.zeros((0, 3))
    prev_ids = []
    prev_vel = None
    for t in range(len(frames)):
        curr = np.asarray(frames[t], float).reshape(-1, 3)
        curr_ids = frame_ids[t]
        if t > 0 and len(prev_ids) and len(curr):
            P = prev_xyz * scale[None, :]
            C = curr * scale[None, :]
            pred = P + (1.0 - 0.0) * (vel_blend * prev_vel if prev_vel is not None else 0.0)
            N, M = (len(P), len(C))
            links = _hun(P, C, pred, np.arange(N), np.arange(M), min(tight_um, loose_um))
            up = {p for p, _ in links}
            uc = {c for _, c in links}
            fp = np.array([i for i in range(N) if i not in up], int)
            fc = np.array([j for j in range(M) if j not in uc], int)
            links += _hun(P, C, pred, fp, fc, loose_um)
            vel = np.zeros((N, 3))
            nv = np.zeros((M, 3))
            for p, c in links:
                edges.append((prev_ids[p], curr_ids[c]))
                vel[p] = (curr[c] - prev_xyz[p]) * scale
            for p, c in links:
                nv[c] = vel[p]
            prev_vel = nv
        else:
            prev_vel = None
        prev_xyz, prev_ids = (curr, curr_ids)
    return TrackGraph(
        node_t=np.array(node_t, np.int64),
        node_z=np.array(node_z, float),
        node_y=np.array(node_y, float),
        node_x=np.array(node_x, float),
        node_ids=np.array(node_ids, np.int64),
        edges=np.array(edges, np.int64).reshape(-1, 2),
        meta={},
    )
