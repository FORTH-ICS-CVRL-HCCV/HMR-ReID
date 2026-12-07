#!/usr/bin/env python3
"""Draw a tracker's MOT-format output on the video frames: one box per person in its identity
colour, labelled with the identity; header with the clip, the tracker and the frame number.
Boxes and identities only (no meshes or textures), so it suits datasets whose terms allow
tracking outputs only (PersonPath22).  Writes H.264 through ffmpeg.

    draw_tracks.py --frames "DIR/{f:06d}.jpg" --track TRACK.txt --out OUT.mp4
                   [--title TEXT] [--fps 30] [--start 1] [--end N] [--width 1280]
"""
import argparse
import os
import subprocess
from collections import defaultdict

import cv2
import numpy as np

# Identity colours: same 8-colour palette as make_viz.py, BGR.
PALETTE_HEX = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8f5fd0", "#c43c3c"]
PALETTE = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in PALETTE_HEX]
INK, PAPER = (40, 40, 40), (250, 250, 248)


def load_track(path):
    out = defaultdict(list)
    for line in open(path):
        v = line.strip().split(",")
        if len(v) >= 6:
            out[int(float(v[0]))].append((int(float(v[1])), *map(float, v[2:6])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int)
    ap.add_argument("--width", type=int, default=1280)
    a = ap.parse_args()
    tr = load_track(a.track)
    f = a.start
    first = cv2.imread(a.frames.format(f=f))
    H, W = first.shape[:2]
    s = a.width / W
    w, h = a.width, int(round(H * s / 2) * 2)
    hdr = 36
    try:
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                               "-s", f"{w}x{h + hdr}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
        put = lambda im: ff.stdin.write(im.tobytes())
    except FileNotFoundError:    # no ffmpeg: MPEG-4 Part 2 through OpenCV
        ff = None
        vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h + hdr))
        put = vw.write
    seen = set()
    while True:
        if a.end and f > a.end:
            break
        p = a.frames.format(f=f)
        if not os.path.exists(p):
            break
        img = cv2.resize(cv2.imread(p), (w, h), interpolation=cv2.INTER_AREA)
        for i, x, y, bw, bh in tr.get(f, []):
            seen.add(i)
            c = PALETTE[(i - 1) % len(PALETTE)]
            p1, p2 = (int(x * s), int(y * s)), (int((x + bw) * s), int((y + bh) * s))
            cv2.rectangle(img, p1, p2, c, 2)
            lab = str(i)
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(img, (p1[0], p1[1] - th - 6), (p1[0] + tw + 6, p1[1]), c, -1)
            cv2.putText(img, lab, (p1[0] + 3, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, PAPER, 1, cv2.LINE_AA)
        bar = np.full((hdr, w, 3), PAPER, np.uint8)
        txt = f"{a.title}   frame {f}   people {len(tr.get(f, []))}   identities so far {len(seen)}"
        cv2.putText(bar, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)
        put(np.vstack([bar, img]))
        f += 1
    if ff:
        ff.stdin.close()
        ff.wait()
    else:
        vw.release()
    print(f"{a.out}: frames {a.start}-{f - 1}")


if __name__ == "__main__":
    main()
