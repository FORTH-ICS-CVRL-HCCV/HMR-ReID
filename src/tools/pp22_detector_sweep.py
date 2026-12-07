#!/usr/bin/env python3
"""Detection coverage of the pipeline's YOLO person detector (yolo.onnx = YOLO11m-pose) on the PersonPath22 subset, as a
function of its confidence threshold and NMS IoU (CPU, OpenCV DNN; no tracking, no avatars).

Runs yolo.onnx on the annotated frames only, with the pipeline's preprocessing (letterbox to 640
with grey 114, RGB, /255), keeps every candidate with conf >= 0.05 (boxes only, cached in --cache),
then for each (threshold, NMS) applies OpenCV NMS and evaluate.py's PP22 filtering, and reports
the share of class-1 GT boxes matched at IoU >= 0.5 (coverage) and the share of kept boxes that
match GT (precision), overall and for GT boxes >= 200 px tall.

Usage: pp22_detector_sweep.py --gt GT --frames "FRAMES/{seq}/{f:06d}.jpg" --yolo yolo.onnx
                              --cache cache.npz [--threads 8]
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import IMG_FULL, filter_pp22, load_pp22_gt, match_frame, seq_length  # noqa: E402

SZ = 640


def detect(net, img):
    H, W = img.shape[:2]
    s = min(SZ / W, SZ / H)
    nw, nh = round(W * s), round(H * s)
    px, py = (SZ - nw) // 2, (SZ - nh) // 2
    canvas = np.full((SZ, SZ, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True))
    o = net.forward()[0]                    # (56, 8400): cx, cy, w, h, conf, 17 x 3 keypoints
    o = o.T if o.shape[0] < o.shape[1] else o
    keep = o[:, 4] >= 0.05
    cx, cy, w, h, c = (o[keep, k] for k in range(5))
    x1 = (cx - w / 2 - px) / s
    y1 = (cy - h / 2 - py) / s
    return np.stack([x1, y1, w / s, h / s, c], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1])
    ap.add_argument("--nms", type=float, nargs="+", default=[0.45, 0.6, 0.7])
    a = ap.parse_args()
    seqs = a.seqs or sorted(s for s in os.listdir(a.gt) if os.path.isdir(os.path.join(a.gt, s, "gt")))

    gts = {}
    for s in seqs:
        ped, distr, ign = load_pp22_gt(os.path.join(a.gt, s, "gt", "gt.txt"))
        full = {f for f, regs in ign.items() if any(r[3] - r[1] >= IMG_FULL for r in regs)}
        ann = [f for f in range(1, seq_length(a.gt, s) + 1) if f not in full]
        gts[s] = (ped, distr, ign, ann)

    cache = dict(np.load(a.cache)) if os.path.exists(a.cache) else {}
    todo = [(s, f) for s in seqs for f in gts[s][3] if f"{s}/{f}" not in cache]
    if todo:
        cv2.setNumThreads(a.threads)
        net = cv2.dnn.readNetFromONNX(a.yolo)
        for k, (s, f) in enumerate(todo):
            cache[f"{s}/{f}"] = detect(net, cv2.imread(a.frames.format(seq=s, f=f)))
            if k % 200 == 199 or k == len(todo) - 1:
                np.savez(a.cache, **cache)
                print(f"[det] {k + 1}/{len(todo)} frames", file=sys.stderr, flush=True)

    print(f"{'thresh':>6s} {'nms':>5s} {'cover%':>7s} {'prec%':>6s} {'cover>=200':>11s} {'boxes/frame':>12s}")
    for nms in a.nms:
        for t in a.thresholds:
            tot = hit = tot2 = hit2 = kept = tp = nf = 0
            for s in seqs:
                ped, distr, ign, ann = gts[s]
                for f in ann:
                    d = cache[f"{s}/{f}"]
                    d = d[d[:, 4] >= t]
                    idx = cv2.dnn.NMSBoxes(d[:, :4].tolist(), d[:, 4].tolist(), t, nms) if len(d) else []
                    idx = np.array(idx, dtype=int).reshape(-1)
                    pr = {f: [(k, x, y, x + w, y + h) for k, (x, y, w, h, _) in enumerate(d[idx])]}
                    pr = filter_pp22(pr, distr, ign)[f]
                    g = ped.get(f, [])
                    m = match_frame(g, pr)
                    got = {gid for gid, _ in m}
                    nf += 1
                    kept += len(pr)
                    tp += len(m)
                    for r in g:
                        tot += 1
                        hit += r[0] in got
                        if r[4] - r[2] >= 200:
                            tot2 += 1
                            hit2 += r[0] in got
            print(f"{t:6.2f} {nms:5.2f} {100.0 * hit / tot:7.1f} {100.0 * tp / max(kept, 1):6.1f} "
                  f"{100.0 * hit2 / tot2:11.1f} {kept / nf:12.1f}")


if __name__ == "__main__":
    main()
