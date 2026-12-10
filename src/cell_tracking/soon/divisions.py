from __future__ import annotations


def gt_divisions(gt):
    """``[(t, parent_row, [child_row, child_row]), ...]`` for GT nodes with two children."""
    row = {int(i): r for r, i in enumerate(gt.node_ids)}
    kids: dict[int, list[int]] = {}
    for p, c in gt.edges:
        kids.setdefault(row[int(p)], []).append(row[int(c)])
    out = []
    for r, cs in kids.items():
        if len(cs) != 2:
            continue
        t = int(gt.node_t[r])
        if all(int(gt.node_t[c]) == t + 1 for c in cs):
            out.append((t, r, sorted(cs)))
    return sorted(out)
