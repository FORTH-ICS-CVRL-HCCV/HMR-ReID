#!/usr/bin/env python3
"""Quality of --focus gating decisions, and the reference's own jitter, from the .pose files.

    focus_decisions.py CLIP_DIR [--thr 10 20 30] [--csv OUT.csv] [--jitter-csv OUT.csv]

CLIP_DIR holds full.pose (ungated reference) and <cue>_<S>.pose (gated runs), as written by
run_focus.sh.

Decisions.  People are followed through a gated run by box IoU between consecutive frames
(Hungarian, IoU >= 0.3): box runs write slot = -1 for everyone, so slot ids cannot be used there,
and following by box in every run keeps the cues comparable.  A retained record carries its
keyframe's box and joints unchanged.  For every person-frame after the person's first regression,
the keyframe k is the last earlier frame on which they were regressed.  True motion is measured on
the reference alone: the gated record at k (a fresh detection box) is matched to a reference person
(box IoU >= 0.5), and that person's persistent slot id gives their reference record at the current
frame f.  The root-relative mean joint displacement between the two reference records is the true
motion since the keyframe.  With "moved" = displacement > thr, a retained person-frame that moved
is a miss, and a regressed one that did not move is a waste.  FSBPOSE1 files do not mark forced
regressions (new detection, the 4-frame hold after motion, the 8-frame cap), so they count as
waste.  FSBPOSE2 files do, and for them waste is also reported for cue-triggered regressions only.

Jitter floor.  On the reference alone, people are followed by their slot id.  Person-frames whose
8-frame displacement is below the clip's 20th percentile are "still".  For them we report the
frame-to-frame displacement and the mean displacement over lags 1..8, i.e. what a gated run would
deviate by even if the person truly did not move.
"""
import argparse
import glob
import os
import struct
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from focus_eval import ROOT, iou  # noqa: E402

REASON_CUE = 2                      # FSBPOSE2: regressed because the cue fired


def load_pose(path):
    """frame -> list of dict(slot, retained, reason, cue, box, cam_t, focal, J); FSBPOSE1 and 2.
    v1 record: <3i frame,slot,retained> <8f box,cam_t,focal> <joints>; v2 adds int reason after
    retained and float cue before the box.  reason is None for v1."""
    data = open(path, "rb").read()
    magic = data[:8]
    assert magic in (b"FSBPOSE1", b"FSBPOSE2"), path
    v2 = magic == b"FSBPOSE2"
    out = defaultdict(list)
    if len(data) < 12:
        return out
    nj = struct.unpack_from("<i", data, 8)[0]
    ni, nf = (4, 9) if v2 else (3, 8)
    rec = 4 * ni + 4 * nf + nj * 12
    off = 12
    while off + rec <= len(data):
        ints = struct.unpack_from(f"<{ni}i", data, off)
        fl = np.frombuffer(data, np.float32, nf, off + 4 * ni)
        J = np.frombuffer(data, np.float32, nj * 3, off + 4 * (ni + nf)).reshape(nj, 3)
        cam = fl[1:] if v2 else fl
        out[ints[0]].append(dict(slot=ints[1], retained=bool(ints[2]),
                                 reason=ints[3] if v2 else None, cue=float(fl[0]) if v2 else None,
                                 box=cam[:4], cam_t=cam[4:7], focal=float(cam[7]), J=J))
        off += rec
    return out


def rel(p):
    return p["J"] - p["J"][ROOT]


def disp_mm(a, b):
    return 1000.0 * np.linalg.norm(rel(a) - rel(b), axis=1).mean()


def match(G, R, thr=0.5):
    """index in G -> index in R, box IoU >= thr."""
    if not G or not R:
        return {}
    M = np.array([[iou(g["box"], r["box"]) for r in R] for g in G])
    gi, ri = linear_sum_assignment(-M)
    return {i: j for i, j in zip(gi, ri) if M[i, j] >= thr}


def decisions(ref, run, thrs):
    """-> (dict thr -> counts, chain statistics)."""
    ref_by_slot = {f: {p["slot"]: p for p in P if p["slot"] >= 0} for f, P in ref.items()}
    chain_of = {}                       # (frame, index) -> chain id
    key_of = {}                         # chain id -> reference slot of the person at the keyframe, keyframe
    recs = []                           # (retained, cue_triggered, displacement_mm)
    n_chain, lost, prev_f = 0, 0, None
    for f in sorted(run):
        G = run[f]
        link = match(run[prev_f], G, 0.3) if prev_f is not None and prev_f == f - 1 else {}
        back = {j: i for i, j in link.items()}
        mref = match(G, ref.get(f, []))
        for j, g in enumerate(G):
            if j in back:
                c = chain_of[(prev_f, back[j])]
            else:
                c, n_chain = n_chain, n_chain + 1
            chain_of[(f, j)] = c
            if c in key_of:
                s, k = key_of[c]
                cur = ref_by_slot.get(f, {}).get(s)
                if cur is not None:
                    recs.append((g["retained"], g["reason"] == REASON_CUE if g["reason"] is not None else True,
                                 disp_mm(cur, ref_by_slot[k][s])))
                else:
                    lost += 1
            if not g["retained"]:
                # a fresh detection: its box locates the person in the reference
                if j in mref and ref[f][mref[j]]["slot"] >= 0:
                    key_of[c] = (ref[f][mref[j]]["slot"], f)
                else:
                    key_of.pop(c, None)
        prev_f = f
    recs = np.array(recs, dtype=float).reshape(-1, 3)
    has_reason = any(g["reason"] is not None for P in run.values() for g in P)
    out = {}
    for t in thrs:
        ret, cue, moved = recs[:, 0] == 1, recs[:, 1] == 1, recs[:, 2] > t
        out[t] = dict(n=len(recs), moved=int(moved.sum()), retained=int(ret.sum()),
                      miss=int((ret & moved).sum()), waste=int((~ret & ~moved).sum()),
                      waste_cue=int((~ret & cue & ~moved).sum()) if has_reason else None,
                      still=int((~moved).sum()))
    return out, dict(chains=n_chain, lost=lost)


def jitter(ref, lag=8):
    by_slot = defaultdict(dict)         # slot -> frame -> pose
    for f, P in ref.items():
        for p in P:
            by_slot[p["slot"]][f] = p
    d8, d1, dlag = [], [], []
    for frames in by_slot.values():
        for f, p in frames.items():
            back = [frames.get(f - l) for l in range(1, lag + 1)]
            if any(b is None for b in back):
                continue
            # guard against a slot jumping to another person: require overlapping boxes
            if iou(p["box"], back[-1]["box"]) < 0.5:
                continue
            d8.append(disp_mm(p, back[-1]))
            d1.append(disp_mm(p, back[0]))
            dlag.append(np.mean([disp_mm(p, b) for b in back]))
    d8, d1, dlag = map(np.array, (d8, d1, dlag))
    if not len(d8):
        return None
    still = d8 <= np.percentile(d8, 20)
    return dict(n=len(d8), n_still=int(still.sum()), d8_p20=float(np.percentile(d8, 20)),
                d1_still=float(d1[still].mean()), dlag_still=float(dlag[still].mean()),
                d1_all=float(d1.mean()), d1_all_median=float(np.median(d1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir")
    ap.add_argument("--thr", type=float, nargs="+", default=[10, 20, 30])
    ap.add_argument("--csv")
    ap.add_argument("--jitter-csv")
    a = ap.parse_args()
    clip = os.path.basename(os.path.normpath(a.clip_dir))
    ref = load_pose(os.path.join(a.clip_dir, "full.pose"))

    rows = []
    runs = sorted(glob.glob(os.path.join(a.clip_dir, "*_*.pose")),
                  key=lambda p: (os.path.basename(p).split("_")[0], float(os.path.basename(p)[:-5].split("_")[1])))
    for path in runs:
        name = os.path.basename(path)[:-5]
        cue, s = name.split("_")
        res, st = decisions(ref, load_pose(path), a.thr)
        print(f"# {name}: {st['chains']} chains, {st['lost']} person-frames without a reference record",
              file=sys.stderr)
        for t, c in res.items():
            moved, still = c["moved"], c["still"]
            rows.append([clip, cue, s, t, c["n"], 100.0 * moved / max(c["n"], 1),
                         100.0 * c["retained"] / max(c["n"], 1),
                         100.0 * c["miss"] / max(moved, 1),            # moved but retained
                         100.0 * (c["retained"] - c["miss"]) / max(c["retained"], 1) if c["retained"] else float("nan"),
                         100.0 * c["waste"] / max(still, 1),           # still but regressed
                         100.0 * c["waste_cue"] / max(still, 1) if c["waste_cue"] is not None else float("nan")])
    hdr = ["clip", "cue", "S", "thr_mm", "decisions", "moved%", "retained%", "miss%_of_moved",
           "precision%_retain_still", "waste%_of_still", "waste_cue%_of_still"]
    print(",".join(hdr))
    for r in rows:
        print(",".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write(",".join(hdr) + "\n")
            for r in rows:
                f.write(",".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + "\n")

    j = jitter(ref)
    if j:
        jh = ["clip"] + list(j)
        print(",".join(jh))
        print(",".join([clip] + [f"{v:.2f}" if isinstance(v, float) else str(v) for v in j.values()]))
        if a.jitter_csv:
            with open(a.jitter_csv, "w") as f:
                f.write(",".join(jh) + "\n")
                f.write(",".join([clip] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in j.values()]) + "\n")


if __name__ == "__main__":
    main()
