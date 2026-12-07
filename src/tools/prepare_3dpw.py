#!/usr/bin/env python3
"""3DPW -> MOTChallenge-style ground truth for identity tracking evaluation.

3DPW annotates only its 1-2 actors per sequence (bystanders are not labelled), with 2D
keypoints (poses2d, 18 joints x [x, y, conf]), one entry per image: entry k is
imageFiles/<seq>/image_<k>.jpg (img_frame_ids indexes the original 60 Hz capture, not the
images, and is not used).
A ground-truth box is the extent of the confident keypoints, padded (the keypoints stop at
the eyes/ears and ankles, a detector box does not), and only on frames where the camera
pose is valid and enough joints are visible.

Writes, per sequence of the chosen split:
    OUT/3DPW-<split>/<seq>/gt/gt.txt     frame,id,x,y,w,h,1,1,1   (1-based frame and id)
    OUT/3DPW-<split>/<seq>/seqinfo.ini
    OUT/seqmaps/3DPW-<split>.txt

Usage: prepare_3dpw.py DATASET_ROOT OUT [--split test] [--pad-x 0.15] [--pad-top 0.25] [--pad-bottom 0.08]
"""
import argparse
import os
import pickle

import cv2
import numpy as np

MIN_JOINTS = 6        # confident joints needed for a box
MIN_CONF = 0.3


def keypoint_box(kp, pad_x, pad_top, pad_bottom):
    """kp: 3 x 18. Returns x1, y1, x2, y2 or None."""
    ok = kp[2] > MIN_CONF
    if ok.sum() < MIN_JOINTS:
        return None
    x, y = kp[0, ok], kp[1, ok]
    x1, x2, y1, y2 = x.min(), x.max(), y.min(), y.max()
    w, h = x2 - x1, y2 - y1
    return x1 - pad_x * w, y1 - pad_top * h, x2 + pad_x * w, y2 + pad_bottom * h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--pad-x", type=float, default=0.15)
    ap.add_argument("--pad-top", type=float, default=0.25)
    ap.add_argument("--pad-bottom", type=float, default=0.08)
    a = ap.parse_args()

    bench = f"3DPW-{a.split}"
    seq_dir = os.path.join(a.root, "sequenceFiles", a.split)
    seqs = sorted(f[:-4] for f in os.listdir(seq_dir) if f.endswith(".pkl"))
    os.makedirs(os.path.join(a.out, "seqmaps"), exist_ok=True)
    with open(os.path.join(a.out, "seqmaps", bench + ".txt"), "w") as f:
        f.write("name\n" + "".join(s + "\n" for s in seqs))

    for s in seqs:
        with open(os.path.join(seq_dir, s + ".pkl"), "rb") as f:
            d = pickle.load(f, encoding="latin1")
        img_dir = os.path.join(a.root, "imageFiles", s)
        n_img = len([x for x in os.listdir(img_dir) if x.endswith(".jpg")])
        img_h, img_w = cv2.imread(os.path.join(img_dir, "image_00000.jpg")).shape[:2]
        valid = np.asarray(d["campose_valid"]).astype(bool)
        rows = []
        for pid, poses in enumerate(d["poses2d"]):
            poses = np.asarray(poses)
            for k in range(len(poses)):
                if not valid[pid, k]:
                    continue
                b = keypoint_box(poses[k], a.pad_x, a.pad_top, a.pad_bottom)
                if b is None:
                    continue
                x1, y1, x2, y2 = b
                rows.append((k + 1, pid + 1, x1, y1, x2 - x1, y2 - y1))
        rows.sort()
        gdir = os.path.join(a.out, bench, s, "gt")
        os.makedirs(gdir, exist_ok=True)
        with open(os.path.join(gdir, "gt.txt"), "w") as f:
            for r in rows:
                f.write("%d,%d,%.2f,%.2f,%.2f,%.2f,1,1,1\n" % r)
        length = n_img
        with open(os.path.join(a.out, bench, s, "seqinfo.ini"), "w") as f:
            f.write(f"[Sequence]\nname={s}\nimDir=imageFiles/{s}\nframeRate=30\n"
                    f"seqLength={length}\nimWidth={img_w}\nimHeight={img_h}\nimExt=.jpg\n")
        print(f"{s}: {len(d['poses2d'])} actors, {len(rows)} boxes, {length} frames")


if __name__ == "__main__":
    main()
