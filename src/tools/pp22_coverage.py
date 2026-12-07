#!/usr/bin/env python3
"""PersonPath22 subset statistics and detection coverage by person size.

Subset statistics (for the protocol description): videos, frames, annotated frames (frames without
a full-frame class-13 ignore region), class-1 GT boxes and identities, median GT box height.

Coverage: of the class-1 GT boxes on annotated frames, the share matched (Hungarian, IoU >= 0.5)
by a tracker's output boxes after evaluate.py's PP22 filtering, binned by GT box height (px) and
by visibility when the GT carries it (column 9).  Since all our configurations share one detector,
the box-only tracker (p2_iou) gives the detection coverage of the pipeline.

Usage: pp22_coverage.py --gt GT --trackers TRK --names p2_iou bytetrack [--seqs ...]
                        [--bins 0 100 200 300 400 600] [--csv out.csv]
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import (CROWD, IMG_FULL, filter_pp22, load_mot, load_pp22_gt,  # noqa: E402
                      match_frame, seq_length)


def visibility(path):
    """(frame, id) -> visibility of class-1 GT rows, when the file has a 9th column."""
    vis = {}
    for line in open(path):
        v = line.strip().split(",")
        if len(v) >= 9 and int(float(v[7])) == 1 and float(v[8]) >= 0:
            vis[int(float(v[0])), int(float(v[1]))] = float(v[8])
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--trackers", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--bins", type=float, nargs="+", default=[0, 100, 200, 300, 400, 600])
    ap.add_argument("--csv")
    a = ap.parse_args()
    seqs = a.seqs or sorted(s for s in os.listdir(a.gt) if os.path.isdir(os.path.join(a.gt, s, "gt")))
    edges = sorted(a.bins)
    bnames = [f"{lo:g}-{hi:g}" for lo, hi in zip(edges, edges[1:])] + [f">={edges[-1]:g}"]
    vedges = [0, 0.25, 0.5, 0.75]
    vnames = ["vis<0.25", "0.25-0.5", "0.5-0.75", ">=0.75"]

    def bin_of(x, e):
        k = 0
        while k + 1 < len(e) and x >= e[k + 1]:
            k += 1
        return k

    frames = annotated = boxes = 0
    ids, heights = set(), []
    data = {}
    for s in seqs:
        path = os.path.join(a.gt, s, "gt", "gt.txt")
        ped, distr, ign = load_pp22_gt(path)
        n = seq_length(a.gt, s)
        full = {f for f, regs in ign.items() if any(r[3] - r[1] >= IMG_FULL for r in regs)}
        ann = [f for f in range(1, n + 1) if f not in full]
        frames += n
        annotated += len(ann)
        for f in ann:
            for r in ped.get(f, []):
                boxes += 1
                ids.add((s, r[0]))
                heights.append(r[4] - r[2])
        data[s] = (ped, distr, ign, ann, visibility(path))
    print(f"subset: {len(seqs)} videos, {frames} frames, {annotated} annotated ({100.0 * annotated / frames:.1f}%), "
          f"{boxes} class-1 GT boxes, {len(ids)} identities, median box height {np.median(heights):.0f} px")

    rows = []
    print(f"{'tracker':16s}{'cover%':>8s}  " + "  ".join(f"{b:>10s}" for b in bnames) + "  |  "
          + "  ".join(f"{b:>9s}" for b in vnames))
    for name in a.names:
        hb = [[0, 0] for _ in bnames]
        vb = [[0, 0] for _ in vnames]
        tot = hit = 0
        for s in seqs:
            ped, distr, ign, ann, vis = data[s]
            pr = filter_pp22(load_mot(os.path.join(a.trackers, name, s + ".txt")), distr, ign)
            for f in ann:
                g = ped.get(f, [])
                if not g:
                    continue
                matched = {gid for gid, _ in match_frame(g, pr.get(f, []))}
                for r in g:
                    m = r[0] in matched
                    tot += 1
                    hit += m
                    b = hb[bin_of(r[4] - r[2], edges)]
                    b[0] += 1
                    b[1] += m
                    if (f, r[0]) in vis:
                        b = vb[bin_of(vis[f, r[0]], vedges)]
                        b[0] += 1
                        b[1] += m
        cell = lambda t, h: f"{100.0 * h / t:5.1f}({t})" if t else "   -   "
        print(f"{name:16s}{100.0 * hit / tot:8.1f}  " + "  ".join(f"{cell(t, h):>10s}" for t, h in hb) + "  |  "
              + "  ".join(f"{cell(t, h):>9s}" for t, h in vb))
        rows.append([name, tot, hit] + [x for t, h in hb for x in (t, h)] + [x for t, h in vb for x in (t, h)])
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("tracker,gt_boxes,covered," + ",".join(f"n_h{b},cov_h{b}" for b in bnames) + ","
                    + ",".join(f"n_{b},cov_{b}" for b in vnames) + "\n")
            for r in rows:
                f.write(",".join(map(str, r)) + "\n")


if __name__ == "__main__":
    main()
