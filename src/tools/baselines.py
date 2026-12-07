#!/usr/bin/env python3
"""Run BoxMOT trackers on the SAME detections our pipeline used, for a fair association comparison.

Detections are read from one of our --track-out files (frame,id,x,y,w,h,score,...): the ids
are ignored, the boxes and detector scores are fed to each tracker frame by frame, together
with the image (appearance trackers crop it for their re-ID network).

    baselines.py --dets OURS_DIR --gt GT --img "ROOT/imageFiles/{seq}/image_{f0:05d}.jpg" \
                 --out TRK_DIR [--trackers bytetrack ocsort botsort ...] [--device cuda:0]

{f0} is the 0-based and {f1} the 1-based frame number.  Writes TRK_DIR/<tracker>/<seq>.txt.

Trackers: bytetrack, ocsort (motion only); botsort, strongsort, deepocsort (motion + OSNet
re-ID embeddings); botsort_long (botsort that keeps lost tracks for the whole sequence, like
our person slots, so long-gap re-identification is possible at all).
"""
import argparse
import configparser
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REID = "osnet_x0_25_msmt17.pt"


def make(name, device, weights_dir):
    import boxmot
    w = Path(weights_dir) / REID
    common = dict(device=device, half=device != "cpu", reid_weights=w)
    if name == "bytetrack":
        return boxmot.ByteTrack(frame_rate=30)
    if name == "ocsort":
        return boxmot.OcSort()
    if name == "botsort":
        return boxmot.BotSort(**common)
    if name == "botsort_long":
        return boxmot.BotSort(track_buffer=10 ** 6, **common)
    if name == "strongsort":
        return boxmot.StrongSort(**common)
    if name == "deepocsort":
        return boxmot.DeepOcSort(**common)
    raise ValueError(name)


def load_dets(path):
    out = defaultdict(list)
    for line in open(path):
        v = line.strip().split(",")
        f = int(v[0])
        x, y, w, h, s = map(float, v[2:7])
        out[f].append([x, y, x + w, y + h, s, 0])
    return out


def seq_length(gt_dir, seq):
    cp = configparser.ConfigParser()
    cp.read(os.path.join(gt_dir, seq, "seqinfo.ini"))
    return int(cp["Sequence"]["seqLength"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trackers", nargs="+",
                    default=["bytetrack", "ocsort", "botsort", "botsort_long", "strongsort", "deepocsort"])
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--weights-dir", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()

    seqs = a.seqs or sorted(f[:-4] for f in os.listdir(a.dets) if f.endswith(".txt"))
    for name in a.trackers:
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        for s in seqs:
            dst = os.path.join(a.out, name, s + ".txt")
            if os.path.exists(dst):
                continue
            dets = load_dets(os.path.join(a.dets, s + ".txt"))
            trk = make(name, a.device, a.weights_dir)
            rows = []
            for f in range(1, seq_length(a.gt, s) + 1):
                img = cv2.imread(a.img.format(seq=s, f0=f - 1, f1=f))
                if img is None:
                    continue
                d = np.array(dets.get(f, []), dtype=np.float32).reshape(-1, 6)
                t = trk.update(d, img)
                for x1, y1, x2, y2, tid, conf, *_ in np.asarray(t).reshape(-1, np.asarray(t).shape[-1] if len(t) else 8):
                    rows.append("%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f,-1,-1,-1\n"
                                % (f, int(tid), x1, y1, x2 - x1, y2 - y1, conf))
            with open(dst + ".part", "w") as fp:
                fp.writelines(rows)
            os.replace(dst + ".part", dst)
            print(f"[{name}] {s}: {len(rows)} boxes", flush=True)


if __name__ == "__main__":
    main()
