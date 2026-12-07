#!/usr/bin/env python3
"""Same- vs different-identity distribution of the appearance discrepancy D, labelled by GT.

Input per sequence: the renderer log of a run with FSB_SKIN_MATCH_DEBUG=1 (lines
"[skin-match] frame F: d0/s0=0.123 d0/s1=..." with 0-based frame, detection and slot) and its
--track-out file (detection d of frame F is the d-th line of that frame; id = slot + 1).
Detections get the GT identity they overlap at IoU >= 0.5; each slot gets the GT identity most
of its boxes have.  A pair (d, s) is "same" when both identities exist and are equal.

    discrepancy_hist.py --gt GT_DIR --seq NAME LOG TRACK [--seq ...] [--filter-unannotated]
                        [--out hist.pdf] [--title 3DPW] [--csv pairs.csv]

Prints the separation statistics (ranges, overlap, ROC AUC of D for same vs different).
"""
import argparse
import os
import re
from collections import Counter, defaultdict

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # run with python -I
from evaluate import iou_matrix, load_mot  # noqa: E402


def parse_log(path):
    """frame (1-based) -> {(d, s): D}"""
    out = defaultdict(dict)
    txt = open(path, errors="ignore").read()
    for m in re.finditer(r"\[skin-match\] frame (\d+):([^\n\[]*)", txt):
        f = int(m.group(1)) + 1
        for d, s, v in re.findall(r"d(\d+)/s(\d+)=(-?\d+\.\d{3})", m.group(2)):
            if float(v) >= 0:
                out[f][(int(d), int(s))] = float(v)
    return out


def load_track_ordered(path):
    """frame -> [(id, x1, y1, x2, y2)] in file order (= detection order)."""
    out = defaultdict(list)
    for line in open(path):
        v = line.split(",")
        f, i = int(v[0]), int(v[1])
        x, y, w, h = map(float, v[2:6])
        out[f].append((i, x, y, x + w, y + h))
    return out


def gt_of_dets(gt, trk):
    """frame -> [gt id or None] per detection."""
    lab = {}
    for f, dets in trk.items():
        g = gt.get(f, [])
        M = iou_matrix(dets, g)
        row = []
        for k in range(len(dets)):
            if M.shape[1] and M[k].max() >= 0.5:
                row.append(g[int(M[k].argmax())][0])
            else:
                row.append(None)
        lab[f] = row
    return lab


def auc(pos, neg):
    """P(D_same < D_diff): rank-based ROC AUC."""
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    rp = ranks[: len(pos)].sum()
    return 1.0 - (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--seq", nargs=3, action="append", metavar=("NAME", "LOG", "TRACK"), required=True)
    ap.add_argument("--out")
    ap.add_argument("--title", help="plot title (dataset name), as in the gating plots")
    ap.add_argument("--csv")
    a = ap.parse_args()

    same, diff = [], []
    for name, log, track in a.seq:
        gt = load_mot(os.path.join(a.gt, name, "gt", "gt.txt"), gt=True)
        trk = load_track_ordered(track)
        dlab = gt_of_dets(gt, trk)
        votes = defaultdict(Counter)
        for f, dets in trk.items():
            for k, d in enumerate(dets):
                if dlab[f][k] is not None:
                    votes[d[0] - 1][dlab[f][k]] += 1
        slot_gt = {s: c.most_common(1)[0][0] for s, c in votes.items()}
        for f, pairs in parse_log(log).items():
            for (d, s), D in pairs.items():
                if f not in dlab or d >= len(dlab[f]):
                    continue
                g = dlab[f][d]
                if g is None or s not in slot_gt:
                    continue
                (same if g == slot_gt[s] else diff).append(D)
    same, diff = np.array(same), np.array(diff)
    print(f"pairs: same {len(same)}, different {len(diff)}")
    for n, v in (("same", same), ("different", diff)):
        if len(v):
            print(f"  {n:9s} median {np.median(v):.3f}  p5 {np.percentile(v, 5):.3f}  p95 {np.percentile(v, 95):.3f}")
    if len(same) and len(diff):
        print(f"  ROC AUC (D separates same from different): {auc(same, diff):.3f}")
        for thr in (0.08, 0.10, 0.12, 0.15):
            print(f"  D<={thr:.2f}: same {100 * (same <= thr).mean():5.1f}%  different {100 * (diff <= thr).mean():5.1f}%")
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("label,D\n")
            f.writelines(f"same,{v}\n" for v in same)
            f.writelines(f"different,{v}\n" for v in diff)
    if a.out and len(same) and len(diff):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # serif text and maths, light grid, title (same look as the gating plots)
        plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                             "axes.spines.right": False, "mathtext.fontset": "dejavuserif"})
        fig, ax = plt.subplots(figsize=(3.3, 2.2))
        bins = np.linspace(0, max(0.4, np.percentile(diff, 99)), 50)
        ax.hist(same, bins, density=True, color="#2a78d6", alpha=0.85, label="same identity",
                edgecolor="white", linewidth=0.5)
        ax.hist(diff, bins, density=True, color="#eb6834", alpha=0.65, label="different identity",
                edgecolor="white", linewidth=0.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.4)   # headroom for the legend and label
        ax.axvline(0.08, color="#444444", lw=1, ls="--")
        ax.annotate("re-entry\nthreshold", (0.08, ax.get_ylim()[1] * 0.97), xytext=(3, 0),
                    textcoords="offset points", fontsize=6.5, color="#444444", ha="left", va="top")
        ax.set_xlabel("appearance discrepancy $D$")
        ax.set_ylabel("density")
        ax.grid(True, color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        if a.title:
            ax.set_title(a.title, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(a.out)


if __name__ == "__main__":
    main()
