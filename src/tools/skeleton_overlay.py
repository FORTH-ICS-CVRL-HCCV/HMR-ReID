#!/usr/bin/env python3
"""Draw each person's recovered skeleton, in their identity colour, over overlay frames.

Reads the --pose-out dump of a render run (FSBPOSE2: per person-frame slot, cam_t, focal and the
127 MHR joints) and draws the main body bones (spine, neck/head, arms to the wrists, legs to the
balls of the feet) projected with the same pinhole model as the mesh (principal point at the
image centre), in the make_viz.py identity palette, with a dark halo so they read on any
background.  Used for the paper's qualitative figure.

    skeleton_overlay.py POSE.bin --frames 150 300 450 --image "RUN/overlay_{f:05d}.jpg" \
                        --out "OUT/cs_f{f}_overlay.jpg" [--width 4] [--offset 0]
--offset: pose frame = image index + offset (the run's --start).
"""
import argparse
import struct
import sys
from collections import defaultdict

import cv2
import numpy as np

PALETTE_HEX = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8f5fd0", "#c43c3c"]
PALETTE = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in PALETTE_HEX]   # BGR
# MHR joint indices (src/core/mhr_joint_table.h)
CHAINS = [
    [1, 34, 35, 36, 37, 110, 113, 126],          # root, spine0-3, neck, head, head top
    [37, 74, 75, 76, 78],                        # l clavicle, upper arm, lower arm, wrist
    [37, 38, 39, 40, 42],                        # r
    [1, 2, 3, 4, 8],                             # l upper leg, lower leg, foot, ball
    [1, 18, 19, 20, 24],                         # r
]


def load_pose(path):
    """frame -> list of dict(slot, cam_t, focal, J[n,3]) from a --pose-out dump (FSBPOSE1/2,
    as focus_eval.py in src_g)."""
    data = open(path, "rb").read()
    assert data[:8] in (b"FSBPOSE1", b"FSBPOSE2"), path
    v2 = data[:8] == b"FSBPOSE2"
    out = defaultdict(list)
    if len(data) < 12:
        return out
    nj = struct.unpack_from("<i", data, 8)[0]
    hdr, nflt = (16, 9) if v2 else (12, 8)
    rec = hdr + 4 * nflt + nj * 12
    off = 12
    while off + rec <= len(data):
        f, slot = struct.unpack_from("<2i", data, off)
        cam = np.frombuffer(data, np.float32, nflt, off + hdr)[1 if v2 else 0:]
        J = np.frombuffer(data, np.float32, nj * 3, off + hdr + 4 * nflt).reshape(nj, 3)
        out[f].append(dict(slot=slot, cam_t=cam[4:7], focal=float(cam[7]), J=J))
        off += rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pose")
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    poses = load_pose(a.pose)
    for f in a.frames:
        img = cv2.imread(a.image.format(f=f))
        if img is None:
            sys.exit("missing " + a.image.format(f=f))
        h, w = img.shape[:2]
        people = poses.get(f + a.offset, [])
        for halo in (True, False):
            for p in people:
                if p["slot"] < 0:
                    continue
                cam = p["J"] + p["cam_t"]
                uv = p["focal"] * cam[:, :2] / cam[:, 2:3] + np.array([w / 2, h / 2])
                col = (20, 20, 20) if halo else PALETTE[p["slot"] % len(PALETTE)]
                lw = a.width + 3 if halo else a.width
                for ch in CHAINS:
                    pts = np.round(uv[ch]).astype(np.int32)
                    cv2.polylines(img, [pts], False, col, lw, cv2.LINE_AA)
                if not halo:
                    for j in sorted({j for ch in CHAINS for j in ch}):
                        cv2.circle(img, tuple(np.round(uv[j]).astype(int)), a.width, (250, 250, 248), -1, cv2.LINE_AA)
        out = a.out.format(f=f)
        cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"{out}: {sum(p['slot'] >= 0 for p in people)} skeletons")


if __name__ == "__main__":
    main()
