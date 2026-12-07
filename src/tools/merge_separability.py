#!/usr/bin/env python3
"""Can the per-vertex appearance discrepancy D tell a returning person from a stranger?

Reads one sequence's --dump-slots (FSBSLOT1) and the matching --track-out (id = slot + 1), labels
each slot with the GT identity it covers (majority over matched frames, IoU >= 0.5 as evaluate.py;
kept only with >= --min-frames matches and purity >= --min-purity), and computes D between slots
exactly as merge_offline.py / SkinColorAccumulator::discrepancy_to do (gain-compensated, min-weight
weighted mean absolute RGB difference over >= 500 co-observed vertices).

Reports, for the merge candidates (pairs never visible in the same frame):
  same / different person pair counts, ROC AUC of D, D quantiles of each class, and the precision
  (fraction of same-person pairs) among candidate pairs with D <= t;
and, for the co-visible pairs (never the same person, so free negatives in every video), their D
quantiles: the calibration question is whether a low quantile of the co-visible D predicts where
different-person candidates start.

--pose POSE (FSBPOSE2 --pose-out of the same run) adds body shape: per slot the median over its
frames of 12 bone lengths of the MHR-127 skeleton (thighs, shins, upper arms, forearms, shoulder
and hip width, pelvis-neck, neck-head), compared as the mean relative difference; reports its AUC
and that of colour + shape (sum of the two distances, each divided by its median over the
co-visible pairs, i.e. calibrated on free negatives).

Usage: merge_separability.py --gt GT_DIR --seq SEQ --slots SLOTS.bin --track TRACK.txt
                             [--pose POSE] [--thr 0.03 0.04 0.05 0.06] [--gain 0.33]
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_mot, match_frame  # noqa: E402

MIN_SHARED = 500
# MHR-127 joint indices (src/core/mhr_joint_table.h): root 1, l_upleg 2, l_lowleg 3, l_foot 4,
# r_upleg 18, r_lowleg 19, r_foot 20, r_uparm 39, r_lowarm 40, r_wrist 42, l_uparm 75,
# l_lowarm 76, l_wrist 78, c_neck 110, c_head 113
BONES = [(2, 3), (3, 4), (18, 19), (19, 20), (75, 76), (76, 78), (39, 40), (40, 42),
         (75, 39), (2, 18), (1, 110), (110, 113)]


def slot_shapes(path, min_frames=10):
    """slot -> median bone-length vector over its non-retained records."""
    from focus_decisions import load_pose
    per = defaultdict(list)
    for recs in load_pose(path).values():
        for r in recs:
            if r["slot"] >= 0 and not r["retained"]:
                J = r["J"]
                per[r["slot"]].append([np.linalg.norm(J[i] - J[j]) for i, j in BONES])
    return {s: np.median(np.array(v), 0) for s, v in per.items() if len(v) >= min_frames}


def shape_dist(a, b):
    return float(np.mean(np.abs(a - b) / ((a + b) / 2)))


def load_slots(path):
    data = open(path, "rb").read()
    assert data[:8] == b"FSBSLOT1", path
    ns, nv = np.frombuffer(data, np.int32, 2, 8)
    off, means, ws = 16, [], []
    for _ in range(ns):
        init = np.frombuffer(data, np.int32, 1, off)[0]
        off += 4
        rgb = np.frombuffer(data, np.float32, nv * 3, off).reshape(nv, 3).astype(np.float64)
        off += nv * 12
        w = np.frombuffer(data, np.float32, nv, off).astype(np.float64)
        off += nv * 4
        if not init:
            w = np.zeros(nv)
        m = np.zeros_like(rgb)
        np.divide(rgb, w[:, None], out=m, where=w[:, None] > 0)
        means.append(m)
        ws.append(w)
    return means, ws


def disc(ma, wa, mb, wb, gain_range):
    sh = (wa > 0) & (wb > 0)
    if sh.sum() < MIN_SHARED:
        return -1.0
    wt = np.minimum(wa[sh], wb[sh])
    a, b = ma[sh], mb[sh]
    g = np.ones(3)
    if gain_range > 0:
        so, oo = (wt[:, None] * a * b).sum(0), (wt[:, None] * b * b).sum(0)
        ok = oo > 1e-9
        g[ok] = np.clip(so[ok] / oo[ok], 1 / (1 + gain_range), 1 + gain_range)
    d = np.abs(a - g * b).sum(1) / 3.0
    return float((wt * d).sum() / wt.sum())


def auc(pos, neg):
    """P(D_same < D_diff), ties count half."""
    if not len(pos) or not len(neg):
        return float("nan")
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] < neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def prec_at_recall(pos, neg, recalls=(0.1, 0.25, 0.5)):
    """Precision of the threshold rule 'distance <= t' at the t that first reaches each recall."""
    pos, neg = np.sort(pos), np.asarray(neg)
    out = []
    for r in recalls:
        if not len(pos):
            out.append(float("nan"))
            continue
        t = pos[max(int(np.ceil(r * len(pos))) - 1, 0)]
        tp, fp = (pos <= t).sum(), (neg <= t).sum()
        out.append(tp / (tp + fp))
    return out


def q(x, ps=(1, 5, 25, 50)):
    return " ".join(f"p{p}={np.percentile(x, p):.3f}" for p in ps) if len(x) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--slots", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--thr", type=float, nargs="+", default=[0.03, 0.04, 0.05, 0.06])
    ap.add_argument("--gain", type=float, default=0.33)
    ap.add_argument("--min-frames", type=int, default=15)
    ap.add_argument("--min-purity", type=float, default=0.8)
    ap.add_argument("--pose")
    a = ap.parse_args()

    gt = load_mot(os.path.join(a.gt, a.seq, "gt", "gt.txt"), gt=True)
    pr = load_mot(a.track)
    hits = defaultdict(Counter)
    frames_of = defaultdict(set)
    for f in sorted(pr):
        for (i, *_) in pr[f]:
            frames_of[i - 1].add(f)
        for gid, pid in match_frame(gt.get(f, []), pr[f]):
            hits[pid - 1][gid] += 1
    label = {}
    for s, c in hits.items():
        g, n = c.most_common(1)[0]
        if sum(c.values()) >= a.min_frames and n / sum(c.values()) >= a.min_purity:
            label[s] = g

    means, ws = load_slots(a.slots)
    slots = sorted(s for s in label if s < len(means) and ws[s].any())
    same, diff, covis = [], [], []
    best = {}            # slot -> (D, other) of its nearest merge candidate (all slots, labelled or not)
    cand = sorted(s for s in frames_of if s < len(means) and ws[s].any())
    for i, s in enumerate(cand):
        for t in cand[i + 1:]:
            if frames_of[s] & frames_of[t]:
                if s in label and t in label:
                    d = disc(means[s], ws[s], means[t], ws[t], a.gain)
                    if d >= 0:
                        covis.append(d)
                continue
            d = disc(means[s], ws[s], means[t], ws[t], a.gain)
            if d < 0:
                continue
            for u, v in ((s, t), (t, s)):
                if u not in best or d < best[u][0]:
                    best[u] = (d, v)
            if s in label and t in label:
                (same if label[s] == label[t] else diff).append(d)
    mutual = {(min(s, t), max(s, t)): d for s, (d, t) in best.items() if best.get(t, (0, -1))[1] == s}
    print(f"{a.seq}: {len(label)} labelled slots of {len(frames_of)}, {len(set(label.values()))} people; "
          f"candidate pairs: {len(same)} same, {len(diff)} different; co-visible pairs: {len(covis)}")
    print(f"  AUC(D separates same from different) = {auc(same, diff):.3f}")
    print(f"  D same      : {q(same, (5, 25, 50, 75))}")
    print(f"  D different : {q(diff)}")
    print(f"  D co-visible: {q(covis)}")
    for t in a.thr:
        ns, nd = sum(d <= t for d in same), sum(d <= t for d in diff)
        prec = ns / (ns + nd) if ns + nd else float("nan")
        print(f"  D <= {t:.3f}: {ns} same, {nd} different candidate pairs (precision {prec:.2f}, "
              f"recall {ns / len(same) if same else float('nan'):.2f})")
    lab = [(d, label[s] == label[t]) for (s, t), d in mutual.items() if s in label and t in label]
    for t in [float("inf")] + a.thr:
        sel = [ok for d, ok in lab if d <= t]
        print(f"  mutual nearest candidates, D <= {t:.3f}: {sum(sel)} same, {len(sel) - sum(sel)} different "
              f"(precision {sum(sel) / len(sel) if sel else float('nan'):.2f})")
    if a.pose:
        shp = slot_shapes(a.pose)
        rows = []        # (colour D, shape d, kind)
        for i, s_ in enumerate(slots):
            for t in slots[i + 1:]:
                if s_ not in shp or t not in shp:
                    continue
                d = disc(means[s_], ws[s_], means[t], ws[t], a.gain)
                if d < 0:
                    continue
                kind = "covis" if frames_of[s_] & frames_of[t] else ("same" if label[s_] == label[t] else "diff")
                rows.append((d, shape_dist(shp[s_], shp[t]), kind))
        get = lambda k, c: [r[c] for r in rows if r[2] == k]
        cv_c, cv_s = np.median(get("covis", 0) or [1]), np.median(get("covis", 1) or [1])
        comb = lambda k: [r[0] / cv_c + r[1] / cv_s for r in rows if r[2] == k]
        print(f"  shape: {len(shp)} slots with >= 10 frames; pairs with both cues: "
              f"{len(get('same', 0))} same, {len(get('diff', 0))} different, {len(get('covis', 0))} co-visible")
        print(f"  AUC colour {auc(get('same', 0), get('diff', 0)):.3f}   shape {auc(get('same', 1), get('diff', 1)):.3f}"
              f"   colour+shape {auc(comb('same'), comb('diff')):.3f}")
        print(f"  shape d same: {q(get('same', 1), (5, 25, 50, 75))}   different: {q(get('diff', 1))}")
        for name, pos, neg in (("colour", get("same", 0), get("diff", 0)), ("shape", get("same", 1), get("diff", 1)),
                               ("colour+shape", comb("same"), comb("diff"))):
            pr = prec_at_recall(pos, neg)
            print(f"  precision at recall 0.10/0.25/0.50, {name:13s}: " + " / ".join(f"{x:.2f}" for x in pr))
    if covis:
        for p in (1, 5):
            t = np.percentile(covis, p)
            ns, nd = sum(d <= t for d in same), sum(d <= t for d in diff)
            print(f"  self-calibrated t = co-visible p{p} = {t:.3f}: {ns} same, {nd} different "
                  f"(precision {ns / (ns + nd) if ns + nd else float('nan'):.2f})")


if __name__ == "__main__":
    main()
