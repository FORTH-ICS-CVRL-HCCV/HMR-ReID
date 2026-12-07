#!/usr/bin/env python3
"""Compute saved vs accuracy lost by --focus: compare a gated run with a full run of the same video.

Both runs write --pose-out (binary skeletons) and a log with the pipeline's "[FSB] total" lines.
People are matched per frame by box IoU (Hungarian, >= 0.5).  For every matched person-frame
the gated run's skeleton is compared with the full run's, which is the reference.

    focus_eval.py --ref full.pose --ref-log full.log --run NAME gated.pose gated.log [--run ...]

Reports, per gated run: share of person-frames served from the retained solution, pipeline ms per
frame (from the logs) and the speed-up over the reference, and the deviation from the reference:
root-relative 3D joint error (mm, MPJPE), camera-space 3D error (mm, includes translation) and 2D
reprojection error (px), as mean and 95th percentile over all matched person-frames, and the mean
over the retained ones only.
"""
import argparse
import re
import struct
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = 1          # MHR joint 1 = pelvis


def load_pose(path):
    """frame -> list of dict(slot, retained, reason, cue, box, cam_t, focal, J[n,3]).

    FSBPOSE1: int frame, slot, retained; float box[4], cam_t[3], focal; joints.
    FSBPOSE2: int frame, slot, retained, reason; float cue, box[4], cam_t[3], focal; joints.
    reason (v2 only): 1 new/unmatched, 2 moved (cue), 3 hold after motion, 4 staleness cap,
    5 retained.  slot is -1 in runs without --skin-color (follow people by box then)."""
    data = open(path, "rb").read()
    magic = data[:8]
    assert magic in (b"FSBPOSE1", b"FSBPOSE2"), path
    v2 = magic == b"FSBPOSE2"
    out = defaultdict(list)
    if len(data) < 12:
        return out
    nj = struct.unpack_from("<i", data, 8)[0]
    hdr = 16 if v2 else 12
    nflt = 9 if v2 else 8
    rec = hdr + 4 * nflt + nj * 12
    off = 12
    while off + rec <= len(data):
        ints = struct.unpack_from("<4i" if v2 else "<3i", data, off)
        f, slot, ret = ints[:3]
        reason = ints[3] if v2 else (5 if ret else 0)
        flt = np.frombuffer(data, np.float32, nflt, off + hdr)
        cue = float(flt[0]) if v2 else -1.0
        cam = flt[1:] if v2 else flt
        J = np.frombuffer(data, np.float32, nj * 3, off + hdr + 4 * nflt).reshape(nj, 3)
        out[f].append(dict(slot=slot, retained=bool(ret), reason=reason, cue=cue, box=cam[:4],
                           cam_t=cam[4:7], focal=float(cam[7]), J=J))
        off += rec
    return out


def frame_ms(log):
    """Pipeline time per processed frame from the '[FSB] total: X ms' lines."""
    v = [float(m.group(1)) for m in re.finditer(r"\[FSB\] total: ([0-9.]+) ms", open(log, errors="ignore").read())]
    return np.array(v)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def project(p):
    cam = p["J"] + p["cam_t"]
    return p["focal"] * cam[:, :2] / cam[:, 2:3]


def compare(ref, run):
    rows = []      # (retained, mpjpe_mm, cam_mm, px)
    for f, R in ref.items():
        G = run.get(f, [])
        if not G:
            continue
        M = np.array([[iou(g["box"], r["box"]) for r in R] for g in G])
        gi, ri = linear_sum_assignment(-M)
        for i, j in zip(gi, ri):
            if M[i, j] < 0.5:
                continue
            g, r = G[i], R[j]
            rel = (g["J"] - g["J"][ROOT]) - (r["J"] - r["J"][ROOT])
            cam = (g["J"] + g["cam_t"]) - (r["J"] + r["cam_t"])
            px = project(g) - project(r)
            rows.append((g["retained"], 1000 * np.linalg.norm(rel, axis=1).mean(),
                         1000 * np.linalg.norm(cam, axis=1).mean(), np.linalg.norm(px, axis=1).mean()))
    return np.array(rows, dtype=float).reshape(-1, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-log", required=True)
    ap.add_argument("--run", nargs=3, action="append", metavar=("NAME", "POSE", "LOG"), required=True)
    ap.add_argument("--csv")
    a = ap.parse_args()

    ref = load_pose(a.ref)
    ref_ms = frame_ms(a.ref_log).mean()
    hdr = ("run", "retained%", "ms/frame", "speedup", "MPJPE", "MPJPE95", "camMM", "camMM95",
           "px", "px95", "MPJPE_ret", "px_ret", "matched")
    print("%-22s" % hdr[0] + "".join("%10s" % h for h in hdr[1:]))
    print("%-22s%10.1f%10.1f%10.2f" % ("reference", 0.0, ref_ms, 1.0))
    lines = []
    for name, pose, log in a.run:
        run = load_pose(pose)
        n_all = sum(len(v) for v in run.values())
        n_ret = sum(p["retained"] for v in run.values() for p in v)
        ms = frame_ms(log).mean()
        c = compare(ref, run)
        ret = c[c[:, 0] == 1]
        vals = [100.0 * n_ret / max(n_all, 1), ms, ref_ms / ms,
                c[:, 1].mean(), np.percentile(c[:, 1], 95), c[:, 2].mean(), np.percentile(c[:, 2], 95),
                c[:, 3].mean(), np.percentile(c[:, 3], 95),
                ret[:, 1].mean() if len(ret) else float("nan"),
                ret[:, 3].mean() if len(ret) else float("nan"), len(c)]
        print("%-22s" % name + "".join("%10.1f" % v if i != 2 else "%10.2f" % v for i, v in enumerate(vals[:-1]))
              + "%10d" % vals[-1])
        lines.append([name] + vals)
    if a.csv:
        with open(a.csv, "w") as f:
            f.write(",".join(hdr) + "\n")
            for l in lines:
                f.write(",".join(str(x) for x in l) + "\n")


if __name__ == "__main__":
    main()
