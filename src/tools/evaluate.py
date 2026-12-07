#!/usr/bin/env python3
"""Score MOT-format tracker outputs: TrackEval (HOTA, CLEAR, Identity) + gap re-identification.

    GT       : GT/<seq>/gt/gt.txt and GT/<seq>/seqinfo.ini       (MOTChallenge layout)
    trackers : TRK/<name>/<seq>.txt                               (frame,id,x,y,w,h,score,...)

--filter-unannotated  (3DPW protocol) drops, per frame, predicted boxes that overlap no
                      ground-truth box at IoU >= 0.5.  3DPW labels only its actors, so a
                      detected bystander would otherwise count as a false positive.
--gap N               re-identification after absence: a GT identity that is matched, then
                      not matched for >= N frames (occluded, left the view, or missed), then
                      matched again, is "re-identified" when it gets the same predicted id
                      on both sides of the gap.  Reports events and the recovered fraction.
--gap-seconds S       the same, with the gap given in seconds: per sequence, N = round(S * frameRate)
                      from seqinfo.ini (for datasets whose videos differ in frame rate).
--person-path-22      PersonPath22 ground truth: only some frames are annotated, the others carry a
                      full-frame class-13 ("crowd") ignore region, and class 8 marks distractors.
                      Scores with TrackEval's PersonPath22 dataset (its preprocessing on), and applies
                      the same filtering to the re-identification metrics: GT = class 1 only;
                      predictions dropped when 95% of the box lies in an ignore region or when they
                      match (Hungarian, IoU >= 0.5) a distractor-class GT box.
Newcomer false re-identification (reported with every run): the complement ReID@gap cannot see.
A tracker that always reuses old ids recovers every re-entry, but also gives people it has never
seen the id of someone else.  Of the GT identities' first matches, "FalseReID" is the fraction
whose predicted id was already matched to a different GT identity earlier in the sequence.
"FalseReID_settled" uses the id the newcomer holds most often over its first N frames instead
(N = the gap, 1 s), so it does not depend on how a tracker labels a track's first frames.
DetRe50 / DetPr50 (last CSV columns): CLEAR detection recall / precision at IoU 0.5, i.e. the share
of GT boxes covered by output boxes (detection coverage) and the share of output boxes that hit GT.

Usage: evaluate.py --gt GT --trackers TRK --names a b c [--filter-unannotated] [--gap 30]
                   [--csv out.csv]
"""
import argparse
import bisect
import configparser
import os
import shutil
import tempfile
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

MATCH_IOU = 0.5


def load_mot(path, gt=False):
    """frame -> list of (id, x1, y1, x2, y2)."""
    out = defaultdict(list)
    if not os.path.exists(path):
        return out
    for line in open(path):
        v = line.strip().split(",")
        if len(v) < 6:
            continue
        if gt and len(v) >= 7 and float(v[6]) == 0:     # gt "consider" flag
            continue
        f, i = int(float(v[0])), int(float(v[1]))
        x, y, w, h = map(float, v[2:6])
        out[f].append((i, x, y, x + w, y + h))
    return out


DISTRACTORS = (2, 7, 8, 12)      # person_on_vehicle, static_person, distractor, reflection
CROWD = 13
IMG_FULL = 1900          # a crowd region at least this wide marks a whole frame as unannotated


def load_pp22_gt(path):
    """PersonPath22 gt.txt -> (pedestrian GT, distractor GT, ignore regions), frame -> list of
    (id, x1, y1, x2, y2)."""
    ped, distr, ign = defaultdict(list), defaultdict(list), defaultdict(list)
    for line in open(path):
        v = line.strip().split(",")
        if len(v) < 8:
            continue
        f, i, c = int(float(v[0])), int(float(v[1])), int(float(v[7]))
        x, y, w, h = map(float, v[2:6])
        r = (i, x, y, x + w, y + h)
        if c == CROWD:
            ign[f].append(r)
        elif c in DISTRACTORS:
            distr[f].append(r)
        elif c == 1 and float(v[6]) != 0:
            ped[f].append(r)
    return ped, distr, ign


def filter_pp22(pr, distr, ign):
    out = defaultdict(list)
    for f, boxes in pr.items():
        drop = set()
        if distr.get(f):
            M = iou_matrix(distr[f], boxes)
            r, c = linear_sum_assignment(-M)
            drop |= {j for i, j in zip(r, c) if M[i, j] >= MATCH_IOU}
        for k, b in enumerate(boxes):
            area = (b[3] - b[1]) * (b[4] - b[2])
            for g in ign.get(f, []):
                ix = max(0.0, min(b[3], g[3]) - max(b[1], g[1]))
                iy = max(0.0, min(b[4], g[4]) - max(b[2], g[2]))
                if area > 0 and ix * iy / area > 0.95:
                    drop.add(k)
                    break
        out[f] = [b for k, b in enumerate(boxes) if k not in drop]
    return out


def iou_matrix(a, b):
    if not a or not b:
        return np.zeros((len(a), len(b)))
    A = np.array([r[1:] for r in a])[:, None, :]
    B = np.array([r[1:] for r in b])[None, :, :]
    ix = np.clip(np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]), 0, None)
    iy = np.clip(np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]), 0, None)
    inter = ix * iy
    area = lambda R: (R[..., 2] - R[..., 0]) * (R[..., 3] - R[..., 1])
    return inter / (area(A) + area(B) - inter + 1e-9)


def match_frame(g, p):
    """Hungarian matching at IoU >= MATCH_IOU: list of (gt_id, pred_id)."""
    M = iou_matrix(g, p)
    if M.size == 0:
        return []
    r, c = linear_sum_assignment(-M)
    return [(g[i][0], p[j][0]) for i, j in zip(r, c) if M[i, j] >= MATCH_IOU]


def seq_length(gt_dir, seq):
    cp = configparser.ConfigParser()
    cp.read(os.path.join(gt_dir, seq, "seqinfo.ini"))
    return int(cp["Sequence"]["seqLength"])


def frame_rate(gt_dir, seq):
    cp = configparser.ConfigParser()
    cp.read(os.path.join(gt_dir, seq, "seqinfo.ini"))
    return float(cp["Sequence"]["frameRate"])


def gap_reid(gt, pr, length, gap, annotated=None):
    """Returns (events, recovered, newcomers, falsely re-identified newcomers, the same with the
    settled id) for one sequence.  The settled id of a newcomer is the predicted id it holds most
    often over its first `gap` frames (the gap length, 1 s); it is false when another GT identity
    held that id before the newcomer first appeared.  Unlike the first-match id, it does not depend
    on whether a tracker labels the first frames of a track tentatively or retroactively.
    annotated (sorted frame list, for sparsely annotated GT): an absence only counts when at
    least one annotated frame lies strictly inside it, so annotation spacing is never a gap."""
    last = {}            # gt id -> (frame, pred id) of its last match
    owners = defaultdict(set)    # pred id -> gt ids it has been matched to
    owned_since = defaultdict(dict)  # pred id -> gt id -> first frame matched
    first = {}           # gt id -> first matched frame
    early = defaultdict(list)    # gt id -> pred ids over its first `gap` frames
    events = recovered = newcomers = false_reid = 0
    for f in range(1, length + 1):
        for gid, pid in match_frame(gt.get(f, []), pr.get(f, [])):
            inside = annotated is None or (gid in last and
                                           bisect.bisect_right(annotated, last[gid][0]) < bisect.bisect_left(annotated, f))
            if gid in last and f - last[gid][0] > gap and inside:
                events += 1
                recovered += pid == last[gid][1]
            elif gid not in last:
                newcomers += 1
                false_reid += bool(owners[pid] - {gid})
                first[gid] = f
            if f - first[gid] < gap:
                early[gid].append(pid)
            owners[pid].add(gid)
            owned_since[pid].setdefault(gid, f)
            last[gid] = (f, pid)
    false_settled = 0
    for gid, pids in early.items():
        settled = max(set(pids), key=pids.count)
        false_settled += any(g != gid and f0 < first[gid] for g, f0 in owned_since[settled].items())
    return events, recovered, newcomers, false_reid, false_settled


def filter_unannotated(gt, pr):
    out = defaultdict(list)
    for f, boxes in pr.items():
        M = iou_matrix(boxes, gt.get(f, []))
        for k, b in enumerate(boxes):
            if M.shape[1] and M[k].max() >= MATCH_IOU:
                out[f].append(b)
    return out


def write_mot(path, pr):
    with open(path, "w") as f:
        for fr in sorted(pr):
            for i, x1, y1, x2, y2 in pr[fr]:
                f.write("%d,%d,%.2f,%.2f,%.2f,%.2f,1,-1,-1,-1\n" % (fr, i, x1, y1, x2 - x1, y2 - y1))


def run_trackeval(gt_dir, trk_dir, names, seqs, pp22=False):
    # TrackEval still uses the aliases NumPy 1.24 removed.
    np.float, np.int, np.bool = float, int, bool
    import trackeval
    ev_cfg = trackeval.Evaluator.get_default_eval_config()
    ev_cfg.update(PRINT_RESULTS=False, PRINT_CONFIG=False, OUTPUT_SUMMARY=False,
                  OUTPUT_DETAILED=False, PLOT_CURVES=False, TIME_PROGRESS=False,
                  USE_PARALLEL=True, NUM_PARALLEL_CORES=8)
    ds_cls = trackeval.datasets.PersonPath22 if pp22 else trackeval.datasets.MotChallenge2DBox
    ds_cfg = ds_cls.get_default_dataset_config()
    ds_cfg.update(GT_FOLDER=gt_dir, TRACKERS_FOLDER=trk_dir, TRACKERS_TO_EVAL=names,
                  SKIP_SPLIT_FOL=True, TRACKER_SUB_FOLDER="", DO_PREPROC=pp22,
                  SEQ_INFO={s: None for s in seqs}, PRINT_CONFIG=False)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = trackeval.Evaluator(ev_cfg).evaluate([ds_cls(ds_cfg)], metrics)
    out = {}
    for n in names:
        c = res[ds_cls.get_class_name()][n]["COMBINED_SEQ"]["pedestrian"]
        out[n] = dict(HOTA=100 * np.mean(c["HOTA"]["HOTA"]), AssA=100 * np.mean(c["HOTA"]["AssA"]),
                      DetA=100 * np.mean(c["HOTA"]["DetA"]), IDF1=100 * c["Identity"]["IDF1"],
                      MOTA=100 * c["CLEAR"]["MOTA"], IDSW=int(c["CLEAR"]["IDSW"]),
                      Frag=int(c["CLEAR"]["Frag"]), DetRe50=100 * c["CLEAR"]["CLR_Re"],
                      DetPr50=100 * c["CLEAR"]["CLR_Pr"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--trackers", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--seqs", nargs="*", help="default: every sequence folder in --gt")
    ap.add_argument("--filter-unannotated", action="store_true")
    ap.add_argument("--person-path-22", action="store_true")
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--gap-seconds", type=float, help="gap in seconds (per-sequence frame rate); overrides --gap")
    ap.add_argument("--csv")
    a = ap.parse_args()

    seqs = a.seqs or sorted(s for s in os.listdir(a.gt) if os.path.isdir(os.path.join(a.gt, s, "gt")))
    work = tempfile.mkdtemp(prefix="reid_eval_")
    gaps = {}
    try:
        for n in a.names:
            os.makedirs(os.path.join(work, n))
            ev = rec = nc = fr = fs = 0
            for s in seqs:
                if a.person_path_22:
                    gt, distr, ign = load_pp22_gt(os.path.join(a.gt, s, "gt", "gt.txt"))
                else:
                    gt = load_mot(os.path.join(a.gt, s, "gt", "gt.txt"), gt=True)
                pr = load_mot(os.path.join(a.trackers, n, s + ".txt"))
                if a.filter_unannotated:
                    pr = filter_unannotated(gt, pr)
                if a.person_path_22:
                    pr = filter_pp22(pr, distr, ign)
                write_mot(os.path.join(work, n, s + ".txt"), pr)
                g = round(a.gap_seconds * frame_rate(a.gt, s)) if a.gap_seconds else a.gap
                ann = None
                if a.person_path_22:          # frames without a full-frame ignore region
                    full = {f for f, regs in ign.items() if any(r[3] - r[1] >= IMG_FULL for r in regs)}
                    ann = [f for f in range(1, seq_length(a.gt, s) + 1) if f not in full]
                e, r, c, x, y = gap_reid(gt, pr, seq_length(a.gt, s), g, ann)
                ev, rec, nc, fr, fs = ev + e, rec + r, nc + c, fr + x, fs + y
            gaps[n] = (ev, rec, nc, fr, fs)
        scores = run_trackeval(a.gt, work, a.names, seqs, pp22=a.person_path_22)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    cols = ["HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag"]
    gap_tag = f"{a.gap_seconds:g}s" if a.gap_seconds else f"{a.gap}"
    hdr = f"{'tracker':28s}" + "".join(f"{c:>8s}" for c in cols) + f"   ReID@{gap_tag} (events)   FalseReID (newcomers)  settled"
    print(hdr + "   DetRe50 DetPr50")
    lines = []
    for n in a.names:
        s = scores[n]
        ev, rec, nc, fr, fs = gaps[n]
        reid = 100 * rec / ev if ev else float("nan")
        false_reid = 100 * fr / nc if nc else float("nan")
        false_settled = 100 * fs / nc if nc else float("nan")
        print(f"{n:28s}" + "".join(f"{s[c]:8.1f}" if isinstance(s[c], float) else f"{s[c]:8d}" for c in cols)
              + f"   {reid:6.1f} ({ev})" + f"           {false_reid:6.1f} ({nc})  {false_settled:6.1f}"
              + f"   {s['DetRe50']:7.1f} {s['DetPr50']:7.1f}")
        lines.append([n] + [s[c] for c in cols] + [reid, ev, false_reid, nc, false_settled,
                                                   s["DetRe50"], s["DetPr50"]])
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("tracker," + ",".join(cols) + f",ReID@{gap_tag},gap_events,FalseReID,newcomers,FalseReID_settled,DetRe50,DetPr50\n")
            for l in lines:
                f.write(",".join(str(x) for x in l) + "\n")


if __name__ == "__main__":
    main()
