#!/usr/bin/env python3
"""CMU Panoptic (one HD view) -> MOTChallenge-style ground truth for identity tracking evaluation.

Panoptic tracks every person in the dome in 3D (hdPose3d_stage1_coco19: per HD frame, bodies with
a persistent id and 19 joints [x, y, z, conf] in cm).  The joints are projected into one HD camera
with its calibration (K, R, t, radial + tangential distortion), and a ground-truth box is the
extent of the confident, in-front-of-camera joints, padded as in prepare_3dpw.py (the joints stop
at the eyes/ears and ankles; a detector box does not), clipped to the image.  The 3D tracker sees
people this view cannot, so a box is dropped when
  - fewer than MIN_JOINTS confident joints project inside the image, or
  - less than MIN_INSIDE of the unclipped box lies inside the image, or
  - nearer people's boxes cover more than MAX_OCCLUDED of it (depth order by mean joint depth).
Everyone in the dome is annotated, so unlike 3DPW no unannotated-bystander filtering is needed.

HD frame k (0-based) is body3DScene_<k>.json and video frame k of <seq>_hd_<cam>.mp4; the
renderer writes frame k as MOT frame k + 1, which is what gt.txt uses.  Only frames in
[start, start + frames) are written; seqLength = start + frames, so the frames before the window
are empty for every method and do not affect the scores.

Writes OUT/Panoptic-<cam>/<seq>/gt/gt.txt (frame,id,x,y,w,h,1,1,visibility), seqinfo.ini, and
OUT/seqmaps/Panoptic-<cam>.txt, and prints per-sequence statistics (boxes, identities, and gaps of
>= --gap frames in which an identity is out of view or hidden, then returns).

Usage: prepare_panoptic.py PANOPTIC_ROOT OUT --seq NAME START FRAMES [--seq ...] [--cam 00_00]
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

MIN_JOINTS = 6
MIN_CONF = 0.1          # Panoptic joint confidences are low-valued; 0.1 is the toolbox's own cut
MIN_INSIDE = 0.3
MAX_OCCLUDED = 0.75
W, H = 1920, 1080


def project(X, cam):
    """X: n x 3 (cm, world) -> n x 2 pixels and n camera-space depths (Panoptic's projectPoints)."""
    K, R, t, d = (np.array(cam[k], dtype=float) for k in ("K", "R", "t", "distCoef"))
    Xc = (R @ X.T + t.reshape(3, 1))
    z = Xc[2]
    x, y = Xc[0] / z, Xc[1] / z
    r = x * x + y * y
    radial = 1 + d[0] * r + d[1] * r * r + d[4] * r * r * r
    xd = x * radial + 2 * d[2] * x * y + d[3] * (r + 2 * x * x)
    yd = y * radial + d[2] * (r + 2 * y * y) + 2 * d[3] * x * y
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return np.stack([u, v], 1), z


def person_box(J, cam, pad_x, pad_top, pad_bottom):
    """J: 19 x 4.  Returns (clipped box, mean depth) or None."""
    ok = J[:, 3] > MIN_CONF
    if ok.sum() < MIN_JOINTS:
        return None
    uv, z = project(J[ok, :3], cam)
    front = z > 10.0
    uv, z = uv[front], z[front]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if inside.sum() < MIN_JOINTS:
        return None
    x1, y1 = uv.min(0)
    x2, y2 = uv.max(0)
    w, h = x2 - x1, y2 - y1
    b = np.array([x1 - pad_x * w, y1 - pad_top * h, x2 + pad_x * w, y2 + pad_bottom * h])
    c = np.array([max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)])
    full = (b[2] - b[0]) * (b[3] - b[1])
    if c[2] <= c[0] or c[3] <= c[1] or (c[2] - c[0]) * (c[3] - c[1]) < MIN_INSIDE * full:
        return None
    return c, float(z.mean())


def visibility(boxes):
    """Fraction of each box not covered by nearer boxes (rasterised at 1/8 resolution)."""
    s = 8
    out = []
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][1])          # near to far
    cover = np.zeros((H // s + 1, W // s + 1), bool)
    vis = {}
    for i in order:
        x1, y1, x2, y2 = (boxes[i][0] / s).astype(int)
        region = cover[y1:y2 + 1, x1:x2 + 1]
        vis[i] = 1.0 - (region.mean() if region.size else 0.0)
        region[:] = True
    for i in range(len(boxes)):
        out.append(vis[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--seq", nargs=3, action="append", metavar=("NAME", "START", "FRAMES"), required=True)
    ap.add_argument("--cam", default="00_00")
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--pad-x", type=float, default=0.15)
    ap.add_argument("--pad-top", type=float, default=0.25)
    ap.add_argument("--pad-bottom", type=float, default=0.08)
    a = ap.parse_args()

    bench = f"Panoptic-{a.cam}"
    os.makedirs(os.path.join(a.out, "seqmaps"), exist_ok=True)
    with open(os.path.join(a.out, "seqmaps", bench + ".txt"), "w") as f:
        f.write("name\n" + "".join(s + "\n" for s, _, _ in a.seq))

    for s, start, frames in a.seq:
        start, frames = int(start), int(frames)
        calib = json.load(open(os.path.join(a.root, s, f"calibration_{s}.json")))
        cam = next(c for c in calib["cameras"] if c["name"] == a.cam and c["type"] == "hd")
        rows, seen, dropped_occ = [], defaultdict(list), 0
        for k in range(start, start + frames):
            p = os.path.join(a.root, s, "hdPose3d_stage1_coco19", f"body3DScene_{k:08d}.json")
            if not os.path.exists(p):
                continue
            bodies = json.load(open(p))["bodies"]
            cand = []
            for b in bodies:
                r = person_box(np.array(b["joints19"], dtype=float).reshape(-1, 4), cam,
                               a.pad_x, a.pad_top, a.pad_bottom)
                if r is not None:
                    cand.append((r[0], r[1], int(b["id"])))
            vis = visibility([(c[0], c[1]) for c in cand])
            for (box, _, pid), v in zip(cand, vis):
                if 1.0 - v > MAX_OCCLUDED:
                    dropped_occ += 1
                    continue
                x1, y1, x2, y2 = box
                rows.append((k + 1, pid + 1, x1, y1, x2 - x1, y2 - y1, v))
                seen[pid + 1].append(k + 1)
        gaps = sum(sum(1 for f0, f1 in zip(fr, fr[1:]) if f1 - f0 > a.gap) for fr in seen.values())
        d = os.path.join(a.out, bench, s)
        os.makedirs(os.path.join(d, "gt"), exist_ok=True)
        with open(os.path.join(d, "gt", "gt.txt"), "w") as f:
            for r in sorted(rows):
                f.write("%d,%d,%.2f,%.2f,%.2f,%.2f,1,1,%.3f\n" % r)
        with open(os.path.join(d, "seqinfo.ini"), "w") as f:
            f.write(f"[Sequence]\nname={s}\nimDir=img1\nframeRate=29.97\nseqLength={start + frames}\n"
                    f"imWidth={W}\nimHeight={H}\nimExt=.jpg\n")
        n_fr = len({r[0] for r in rows})
        print(f"{s} [{start}, {start + frames}): {len(rows)} boxes on {n_fr} frames "
              f"({len(rows) / max(n_fr, 1):.1f}/frame), {len(seen)} identities, "
              f"{gaps} gaps > {a.gap} frames, {dropped_occ} boxes dropped as occluded")


if __name__ == "__main__":
    main()
