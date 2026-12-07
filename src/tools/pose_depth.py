#!/usr/bin/env python3
"""Camera distance of the people in --pose-out dumps: median and p90 of pred_cam_t z per video.

--pose-out format (fast_sam_3dbody_render.cpp): "FSBPOSE2", int32 joint count, then per person
int32 frame, slot, retained, focus reason; float focus cue, bbox[4], cam_t[3], focal; joints[n*3].

Usage: pose_depth.py DUMP.bin [DUMP.bin ...] [--csv out.csv]
"""
import argparse
import os

import numpy as np


def load_z(path):
    with open(path, "rb") as f:
        buf = f.read()
    assert buf[:8] == b"FSBPOSE2", path
    if len(buf) < 12:
        return np.zeros(0, np.float32)
    nj = int(np.frombuffer(buf, np.int32, 1, 8)[0])
    rec = 4 + 9 + 3 * nj                      # 4-byte words per person
    n = (len(buf) - 12) // (4 * rec)
    words = np.frombuffer(buf, np.float32, n * rec, 12).reshape(n, rec)
    return words[:, 4 + 7]                    # cam_t z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows, allz = [], []
    print(f"{'video':24s}{'people':>8s}{'median z':>10s}{'p90 z':>8s}{'max z':>8s}")
    for p in a.dumps:
        z = load_z(p)
        allz.append(z)
        name = os.path.basename(p).rsplit(".", 1)[0]
        med, p90, mx = (np.median(z), np.percentile(z, 90), z.max()) if len(z) else (np.nan,) * 3
        print(f"{name:24s}{len(z):8d}{med:10.1f}{p90:8.1f}{mx:8.1f}")
        rows.append((name, len(z), med, p90, mx))
    z = np.concatenate(allz)
    print(f"{'ALL':24s}{len(z):8d}{np.median(z):10.1f}{np.percentile(z, 90):8.1f}{z.max():8.1f}")
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("video,people,median_z,p90_z,max_z\n")
            for r in rows + [("ALL", len(z), np.median(z), np.percentile(z, 90), z.max())]:
                f.write("%s,%d,%.3f,%.3f,%.3f\n" % r)


if __name__ == "__main__":
    main()
