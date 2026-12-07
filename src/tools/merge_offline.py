#!/usr/bin/env python3
"""Re-run the offline, revisable association (merge_tracklets) without re-running inference.

    merge_offline.py SLOTS.bin TRACK.txt --thr 0.08 0.10 0.12 --out-dir DIR [--gain 0.33]

SLOTS.bin is fast_sam_3dbody_render --dump-slots (FSBSLOT1), TRACK.txt the matching --track-out
(MOT rows, id = slot + 1).  For every threshold writes DIR/merged_<thr>.txt with the ids
replaced by the merged people, numbered by first appearance.  Mirrors fsb::merge_tracklets and
SkinColorAccumulator::discrepancy_to (skin_color.cpp): gain-compensated, min-weight weighted mean
absolute RGB difference over co-observed vertices (>= 500), average linkage, cannot-link between
slots seen in the same frame.
"""
import argparse
import os

import numpy as np

MIN_SHARED = 500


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slots")
    ap.add_argument("track")
    ap.add_argument("--thr", type=float, nargs="+", required=True)
    ap.add_argument("--gain", type=float, default=0.33)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    means, ws = load_slots(a.slots)
    rows = np.loadtxt(a.track, delimiter=",", ndmin=2)
    frames, slots = rows[:, 0].astype(int), rows[:, 1].astype(int) - 1
    S = max(len(means), slots.max() + 1)
    first = np.full(S, np.iinfo(np.int32).max)
    np.minimum.at(first, slots, frames)
    cannot = np.zeros((S, S), bool)
    for f in np.unique(frames):
        s = np.unique(slots[frames == f])
        cannot[np.ix_(s, s)] = True
    np.fill_diagonal(cannot, False)

    D = np.full((S, S), -1.0)
    for s in range(len(means)):
        for t in range(s + 1, len(means)):
            if not cannot[s, t] and ws[s].any() and ws[t].any():
                D[s, t] = D[t, s] = disc(means[s], ws[s], means[t], ws[t], a.gain)

    os.makedirs(a.out_dir, exist_ok=True)
    for thr in a.thr:
        cl = [[s] for s in range(S)]
        while True:
            best, bp = thr, None
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    ix = np.ix_(cl[i], cl[j])
                    if cannot[ix].any():
                        continue
                    d = D[ix]
                    d = d[d >= 0]
                    if d.size and d.mean() <= best:     # ties: the later pair wins, as in C++
                        best, bp = d.mean(), (i, j)
            if bp is None:
                break
            i, j = bp
            cl[i] += cl[j]
            del cl[j]
        order = sorted(range(len(cl)), key=lambda c: (min(first[s] for s in cl[c]), c))
        pid = np.full(S, -1)
        for k, c in enumerate(order):
            pid[cl[c]] = k
        out = rows.copy()
        out[:, 1] = pid[slots] + 1
        path = os.path.join(a.out_dir, "merged_%.3f.txt" % thr)
        with open(path, "w") as f:
            for r in out:
                f.write("%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f,-1,-1,-1\n" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6]))
        print("thr %.3f: %d slots -> %d people (%s)" % (thr, S, len(cl), path))


if __name__ == "__main__":
    main()
