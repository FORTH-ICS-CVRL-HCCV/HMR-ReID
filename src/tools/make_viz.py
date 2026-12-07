#!/usr/bin/env python3
"""Compose an illustration video (and paper stills) from one make_viz.sh renderer run.

Per frame:
  top-left   the input frame with each person's box in their identity colour, labelled with the
             identity, the appearance discrepancy D to their own slot and (with --focus) whether
             the HMR network ran for them ("regressed") or their previous solution was reused;
  top-right  the textured mesh overlay (per-vertex colours accumulated from the video);
  bottom     the posed mesh of each person in view, in their accumulated colours, spinning
             (--skin-turntable), each column labelled with its identity;
  header     frame number, people, regressed / reused, pipeline ms, slots so far.

    make_viz.py RUN_DIR OUT.mp4 --source PATTERN_OR_VIDEO [--start N] [--fps F]
                [--stills 120,300] [--width 1920]

RUN_DIR holds overlay_%05d.jpg, turntable_%05d.jpg, track.txt, pose.bin and render.log.
Stills are written next to OUT as <stem>_f<frame>_{panel,input,overlay,avatars}.png.
"""
import argparse
import glob
import os
import re
import struct
import subprocess
import sys
from collections import defaultdict

import cv2
import numpy as np

# Identity colours: the validated 8-slot categorical palette (dataviz reference), BGR.
PALETTE_HEX = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8f5fd0", "#c43c3c"]
PALETTE = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in PALETTE_HEX]
INK = (40, 40, 40)
PAPER = (250, 250, 248)


def id_colour(i):
    return PALETTE[(i - 1) % len(PALETTE)]


def load_track(path):
    out = defaultdict(list)
    for line in open(path):
        v = line.split(",")
        f, i = int(v[0]), int(v[1])
        x, y, w, h = map(float, v[2:6])
        out[f].append((i, x, y, x + w, y + h))
    return out


def load_retained(path):
    """frame -> [retained] in detection order (from --pose-out)."""
    out = defaultdict(list)
    if not os.path.exists(path):
        return out
    data = open(path, "rb").read()
    if len(data) < 12:
        return out
    nj = struct.unpack_from("<i", data, 8)[0]
    rec, off = 12 + 32 + nj * 12, 12
    while off + rec <= len(data):
        f, _, ret = struct.unpack_from("<3i", data, off)
        out[f].append(bool(ret))
        off += rec
    return out


def load_log(path):
    """frame -> dict(ms, regressed, detected) and frame -> {(d, s): D}."""
    txt = open(path, errors="ignore").read()
    stats = {}
    f = 0
    for m in re.finditer(r"\[FSB\] total: ([0-9.]+) ms\s+\((?:(\d+) of )?(\d+) persons", txt):
        f += 1
        det = int(m.group(3))
        reg = int(m.group(2)) if m.group(2) is not None else det
        stats[f] = dict(ms=float(m.group(1)), regressed=reg, detected=det)
    disc = defaultdict(dict)
    for m in re.finditer(r"\[skin-match\] frame (\d+):([^\n\[]*)", txt):
        fr = int(m.group(1)) + 1
        for d, s, v in re.findall(r"d(\d+)/s(\d+)=(-?\d+\.\d{3})", m.group(2)):
            disc[fr][(int(d), int(s))] = float(v)
    return stats, disc


FONT_DIR = "/usr/share/fonts/opentype/inter"
_fonts = {}


def _font(scale, thick):
    """Inter (Regular, or SemiBold for thick text) at a pixel size matching the old
    cv2.FONT_HERSHEY_SIMPLEX `scale`; falls back to PIL's default font."""
    from PIL import ImageFont
    key = (round(scale, 2), thick > 1)
    if key not in _fonts:
        size = max(8, int(round(30 * scale)))
        cands = [os.path.join(FONT_DIR, "Inter-SemiBold.otf" if thick > 1 else "Inter-Regular.otf"),
                 "/usr/share/fonts/truetype/dejavu/" + ("DejaVuSans-Bold.ttf" if thick > 1 else "DejaVuSans.ttf")]
        _fonts[key] = None
        for path in cands:          # Inter where installed, else DejaVu Sans
            try:
                _fonts[key] = ImageFont.truetype(path, size)
                break
            except OSError:
                pass
        if _fonts[key] is None:
            _fonts[key] = ImageFont.load_default()
    return _fonts[key]


def text_size(s, scale=0.6, thick=1):
    l, t, r, b = _font(scale, thick).getbbox(s)
    return r - l, b - t


def text(img, s, org, scale=0.6, colour=INK, thick=1, bg=None):
    """Draw s with its baseline-left at org (as cv2.putText); returns the text width."""
    from PIL import Image, ImageDraw
    font = _font(scale, thick)
    l, t, r, b = font.getbbox(s)
    w, h = r - l, b - t
    x, y = org
    pad = 4
    x0, y0 = max(0, x - pad), max(0, y - h - pad - 2)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + pad + 2)
    if x1 <= x0 or y1 <= y0:
        return w
    roi = img[y0:y1, x0:x1]
    if bg is not None:
        roi[:] = bg
    pil = Image.fromarray(roi[:, :, ::-1].copy())
    ImageDraw.Draw(pil).text((x - x0 - l, y - y0 - b), s, font=font, fill=tuple(colour[::-1]))
    roi[:] = np.asarray(pil)[:, :, ::-1]
    return w


def label_colour(bg):
    """Black or white text, whichever reads on the identity colour."""
    b, g, r = bg
    return (20, 20, 20) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)


def draw_input(frame, dets, retained, disc, f, scale):
    img = frame.copy()
    th = max(2, int(round(3 * scale)))
    for i, x1, y1, x2, y2 in dets:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), id_colour(i), th, cv2.LINE_AA)
    for k, (i, x1, y1, x2, y2) in enumerate(dets):       # labels on top of every box
        c = id_colour(i)
        parts = [f"ID {i}"]
        D = disc.get(f, {}).get((k, i - 1))
        if D is not None and D >= 0:
            parts.append(f"D={D:.2f}")
        if k < len(retained):
            parts.append("reused" if retained[k] else "regressed")
        s = "  ".join(parts)
        text(img, s, (int(x1) + 4, max(int(y1) - 6, 18)), 0.55 * scale, label_colour(c),
             max(1, int(round(1.5 * scale))), bg=c)
    return img


def person_images(run, f, tt, dets):
    """[(id, image)] with one person per image: the FSB_SKIN_TURNTABLE_SPLIT renders when
    present (one fixed scale), else the columns of the combined turntable frame."""
    ids = sorted(i for i, *_ in dets)
    for ext in ("png", "jpg"):
        split = [(i, os.path.join(run, f"turntable_{f:05d}_id{i}.{ext}")) for i in ids]
        if split and all(os.path.exists(p) for _, p in split):
            return [(i, cv2.imread(p, cv2.IMREAD_UNCHANGED)) for i, p in split]
    if tt is None or not ids:
        return []
    cw = tt.shape[1] / len(ids)
    return [(i, tt[:, int(k * cw):int((k + 1) * cw)]) for k, i in enumerate(ids)]


def fg_mask(im):
    """True on the person: alpha > 0 for RGBA PNGs (FSB_SKIN_TURNTABLE_PNG); for old JPEG runs,
    everything but the key colour (sampled in a corner), keyed area grown by a pixel."""
    if im.ndim == 3 and im.shape[2] == 4:
        return im[:, :, 3] > 8
    keyed = (np.abs(im.astype(int) - im[2, 2].astype(int)).sum(2) <= 150).astype(np.uint8)
    return cv2.dilate(keyed, np.ones((3, 3), np.uint8)) == 0


def on_paper(im):
    """BGR image on the page colour: alpha-composited for RGBA, keyed otherwise."""
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        return (im[:, :, :3] * a + np.array(PAPER, np.float32) * (1 - a)).astype(np.uint8)
    out = im.copy()
    out[~fg_mask(im)] = PAPER
    return out


def clip_geometry(paths, step=3):
    """One crop window for the whole clip: the vertical band and the half-width about the
    image centre (the turning axis of a FSB_SKIN_TURNTABLE_SPLIT render) that hold every
    silhouette, so no frame is ever scaled or shifted on its own."""
    lo = hi = None
    halves = []
    for p in paths[::step]:
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        fg = fg_mask(im)
        ys = np.nonzero(fg.any(1))[0]
        xs = np.nonzero(fg.any(0))[0]
        if not len(ys):
            continue
        lo = ys.min() if lo is None else min(lo, ys.min())
        hi = ys.max() if hi is None else max(hi, ys.max())
        cx = im.shape[1] / 2
        halves.append(int(max(cx - xs.min(), xs.max() - cx)))
    if lo is None:
        return None
    # half: crop window (never cuts an arm); cell: spacing between people, sized for the
    # usual pose so a single arms-out frame does not shrink the whole clip (arms may overlap).
    return dict(y0=max(0, lo - 8), y1=hi + 8, half=max(halves) + 6,
                cell=int(np.percentile(halves, 90)) + 6)


def avatar_scale(geom, max_people, width, height, gap=18):
    """The one scale used for every frame: fits max_people cells side by side."""
    body_h = height - 40
    s = body_h / (geom["y1"] - geom["y0"])
    # outer people's widest crops + the spacing between centres must fit
    need = (max_people - 1) * (2 * geom["cell"] * s + gap) + 2 * geom["half"] * s
    if need > width:
        s *= (width - (max_people - 1) * gap) / (need - (max_people - 1) * gap)
    return s


def draw_avatars(people, width, height, geom, scale, gap=18, cols=None, ncols=None, alphas=None):
    """Each person cut out of the key colour inside the clip-wide window, centred on their
    turning axis, at the clip-wide scale; cells laid out left to right in identity order, or,
    with cols/ncols (StripLayout), in fixed columns faded by alphas."""
    strip = np.full((height, width, 3), PAPER, np.uint8)
    if not people or geom is None:
        return strip
    body_h = height - 40
    cells = []
    for i, im in people:
        if im is None:
            continue
        cx = im.shape[1] // 2
        x0, x1 = max(0, cx - geom["half"]), min(im.shape[1], cx + geom["half"])
        c = on_paper(im[geom["y0"]:geom["y1"], x0:x1])
        cells.append((i, cv2.resize(c, (max(1, int(c.shape[1] * scale)), max(1, int(c.shape[0] * scale))),
                                    interpolation=cv2.INTER_AREA)))
    if not cells:
        return strip
    pitch = 2 * geom["cell"] * scale + gap          # centre-to-centre distance
    first = width / 2 - pitch * ((ncols or len(cells)) - 1) / 2
    for k, (i, c) in enumerate(cells):
        alpha = alphas.get(i, 1.0) if alphas else 1.0
        if alpha <= 0:
            continue
        if alpha < 1:                                  # fade: blend towards the page colour
            c = (c.astype(np.float32) * alpha + np.array(PAPER, np.float32) * (1 - alpha)).astype(np.uint8)
        cx = int(round(first + (cols[i] if cols else k) * pitch))
        h = min(c.shape[0], body_h)
        y = 36 + (body_h - h) // 2
        x0 = cx - c.shape[1] // 2
        sx0, sx1 = max(0, x0), min(width, x0 + c.shape[1])
        if sx1 <= sx0:
            continue
        cc = c[c.shape[0] - h:, sx0 - x0:sx1 - x0]
        region = strip[y:y + h, sx0:sx1]
        person = np.any(cc != PAPER, axis=2)          # neighbours' arms may overlap: keep people
        region[person] = cc[person]
        col = id_colour(i)
        if alpha < 1:
            col = tuple(int(v * alpha + p * (1 - alpha)) for v, p in zip(col, PAPER))
        lbl = f"ID {i}"
        tw, _ = text_size(lbl, 0.6, 2)
        text(strip, lbl, (cx - tw // 2, 24), 0.6, label_colour(col), 2, bg=col)
    return strip


class StripLayout:
    """Steadies the avatar strip: a person enters after being seen in `enter` frames (a decaying
    count, so one-frame detections never show), keeps one column until absent for `hold` frames
    (shown with their last render meanwhile), and fades in and out over `fade` frames.  At most
    `ncols` people; later arrivals wait for a free column."""

    def __init__(self, ncols, enter, hold, fade):
        self.ncols, self.enter, self.hold, self.fade = ncols, enter, hold, fade
        self.seen = {}        # id -> decaying visibility count
        self.col = {}         # id -> column, for people in the strip
        self.since = {}       # id -> frame they entered
        self.last = {}        # id -> (frame last seen, last image)

    def update(self, f, people):
        vis = {i: im for i, im in people if im is not None}
        for i in set(self.seen) | set(vis):
            self.seen[i] = self.seen.get(i, 0) + 1 if i in vis else max(0, self.seen.get(i, 0) - 1)
        for i, im in vis.items():
            self.last[i] = (f, im)
        for i in [i for i in self.col if f - self.last[i][0] > self.hold]:
            del self.col[i], self.since[i]
        free = sorted(set(range(self.ncols)) - set(self.col.values()))
        for i in sorted(vis, key=lambda i: -self.seen[i]):
            if i not in self.col and self.seen[i] >= self.enter and free:
                self.col[i], self.since[i] = free.pop(0), f
        alphas = {}
        for i in self.col:
            a_in = (f - self.since[i] + 1) / self.fade
            a_out = (self.hold - (f - self.last[i][0]) + 1) / self.fade
            alphas[i] = max(0.0, min(1.0, a_in, a_out))
        people = [(i, self.last[i][1]) for i in sorted(self.col)]
        return people, dict(self.col), alphas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--fps", type=float, default=0)
    ap.add_argument("--stills", default="")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--strip-max", type=int, default=8, help="most people in the avatar strip")
    ap.add_argument("--strip-enter", type=float, default=0.4, help="seconds seen before a person enters the strip")
    ap.add_argument("--strip-hold", type=float, default=1.5, help="seconds a person stays after last seen")
    ap.add_argument("--strip-fade", type=float, default=0.3, help="fade in/out, seconds")
    a = ap.parse_args()

    track = load_track(os.path.join(a.run, "track.txt"))
    retained = load_retained(os.path.join(a.run, "pose.bin"))
    stats, disc = load_log(os.path.join(a.run, "render.log"))
    overlays = sorted(glob.glob(os.path.join(a.run, "overlay_*.jpg")))
    # The renderer numbers track.txt, pose.bin and the [skin-match] lines by absolute video frame
    # (--start + i), while overlays, turntables and the timing lines count from 1: re-key the
    # former to the clip's own frame count.
    if a.start and track and min(track) > a.start:
        def shift(d):
            out = defaultdict(d.default_factory) if isinstance(d, defaultdict) else {}
            out.update((k - a.start, v) for k, v in d.items())
            return out
        track, retained, disc, label_maps = shift(track), shift(retained), shift(disc), shift(label_maps)
    tts = sorted(glob.glob(os.path.join(a.run, "turntable_[0-9][0-9][0-9][0-9][0-9].png")) or
                 glob.glob(os.path.join(a.run, "turntable_[0-9][0-9][0-9][0-9][0-9].jpg")))
    splits = sorted(glob.glob(os.path.join(a.run, "turntable_*_id*.png")) or
                    glob.glob(os.path.join(a.run, "turntable_*_id*.jpg")))
    if not overlays:
        sys.exit("no overlay frames in " + a.run)
    stills = {int(s) for s in a.stills.split(",") if s.strip()}
    geom = clip_geometry(splits) if splits else None
    max_people = max((len(v) for v in track.values()), default=1)

    cap = cv2.VideoCapture(a.source)
    if a.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    ncols = max(1, min(max_people, a.strip_max))
    layout = StripLayout(ncols, max(1, round(a.strip_enter * fps)), max(1, round(a.strip_hold * fps)),
                         max(1, round(a.strip_fade * fps)))

    W = a.width
    half = W // 2
    writer = None
    slots_seen = set()
    tmp = a.out + ".part.mp4"
    stem = os.path.splitext(a.out)[0]
    for f, ov_path in enumerate(overlays, start=1):
        ok, frame = cap.read()
        if not ok:
            break
        ov = cv2.imread(ov_path)
        if ov.shape[:2] != frame.shape[:2]:
            ov = cv2.resize(ov, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_AREA)
        dets = track.get(f, [])
        slots_seen.update(i for i, *_ in dets)
        scale = frame.shape[1] / 1280.0
        inp = draw_input(frame, dets, retained.get(f, []), disc, f, max(scale, 1.0))

        portrait = frame.shape[0] > frame.shape[1]
        tt_img = cv2.imread(tts[f - 1], cv2.IMREAD_UNCHANGED) if f - 1 < len(tts) else None
        people = person_images(a.run, f, tt_img, dets)
        shown, cols, alphas = layout.update(f, people)
        if portrait:
            # input | mesh | avatars, side by side
            cw3 = int(W * 0.3)                       # input 30%, mesh 30%, avatars 40%
            ph = int(round(frame.shape[0] * cw3 / frame.shape[1]))
            strip = draw_avatars(shown, W - 2 * cw3, ph, geom,
                                 avatar_scale(geom, ncols, W - 2 * cw3, ph) if geom else 1.0,
                                 cols=cols, ncols=ncols, alphas=alphas)
            top = np.hstack([cv2.resize(inp, (cw3, ph), interpolation=cv2.INTER_AREA),
                             cv2.resize(ov, (cw3, ph), interpolation=cv2.INTER_AREA), strip])
        else:
            ph = int(round(frame.shape[0] * half / frame.shape[1]))
            top = np.hstack([cv2.resize(inp, (half, ph), interpolation=cv2.INTER_AREA),
                             cv2.resize(ov, (W - half, ph), interpolation=cv2.INTER_AREA)])
            strip_h = int(round(ph * 0.7))
            strip = draw_avatars(shown, W, strip_h, geom,
                                 avatar_scale(geom, ncols, W, strip_h) if geom else 1.0,
                                 cols=cols, ncols=ncols, alphas=alphas)

        header = np.full((44, W, 3), PAPER, np.uint8)
        st = stats.get(f, {})
        parts = [f"frame {f + a.start}", f"people {len(dets)}"]
        if st:
            parts.append(f"regressed {st['regressed']} / reused {st['detected'] - st['regressed']}")
            parts.append(f"pipeline {st['ms']:.0f} ms")
        parts.append(f"identities so far {len(slots_seen)}")
        x = 14
        for p in parts:
            x += text(header, p, (x, 29), 0.7, INK, 1) + 36
        labels = np.full((26, W, 3), PAPER, np.uint8)
        if portrait:
            text(labels, "input, identity boxes", (14, 19), 0.55, INK)
            text(labels, "textured mesh", (int(W * 0.3) + 14, 19), 0.55, INK)
            text(labels, "accumulated appearance per identity", (2 * int(W * 0.3) + 14, 19), 0.55, INK)
            panel = np.vstack([header, labels, top])
        else:
            text(labels, "input, identity boxes", (14, 19), 0.55, INK)
            text(labels, "textured mesh (per-vertex colour accumulated from the video)", (half + 14, 19), 0.55, INK)
            lab2 = np.full((26, W, 3), PAPER, np.uint8)
            text(lab2, "accumulated appearance of each visible person", (14, 19), 0.55, INK)
            panel = np.vstack([header, labels, top, lab2, strip])

        if writer is None:
            writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (panel.shape[1], panel.shape[0]))
        writer.write(panel)
        if f + a.start in stills:
            cv2.imwrite(f"{stem}_f{f + a.start}_panel.png", panel)
            cv2.imwrite(f"{stem}_f{f + a.start}_input.png", inp)
            cv2.imwrite(f"{stem}_f{f + a.start}_overlay.png", ov)
            if people:               # the cut-out avatars, full resolution, on the page colour
                if geom:
                    ah = geom["y1"] - geom["y0"] + 40
                    aw = (len(people) - 1) * (2 * geom["cell"] + 18) + 2 * geom["half"]
                    cv2.imwrite(f"{stem}_f{f + a.start}_avatars.png",
                                draw_avatars(people, aw, ah, geom, 1.0))
    if writer is None:
        sys.exit("nothing written")
    writer.release()
    # re-encode to H.264 so it plays everywhere
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "20", a.out])
    except FileNotFoundError:    # no ffmpeg: keep the MPEG-4 Part 2 file
        r = subprocess.CompletedProcess([], 1)
    if r.returncode == 0:
        os.remove(tmp)
    else:
        os.replace(tmp, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
