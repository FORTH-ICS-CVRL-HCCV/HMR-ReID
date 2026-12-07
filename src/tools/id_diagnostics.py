#!/usr/bin/env python3
"""Where identities go wrong: re-entry outcomes by gap length, and identity splits vs merges.

Uses the same per-frame matching as evaluate.py (Hungarian, IoU >= 0.5).

Re-entry (a GT identity matched, unmatched for > N frames, matched again), by outcome:
  recovered   the same predicted id as before the gap
  new         a predicted id never matched to any other GT identity so far (the track split;
              a conservative error: nobody else's history is corrupted)
  swap        a predicted id previously matched to a different GT identity (the tracker
              confused two people; the worse error)
and the recovered fraction per gap-length bin (seconds).

Continuous tracking (no gap): identity switches between consecutive matched frames <= N apart,
split the same way into new / swap.

Identity purity, frame-weighted over matched boxes:
  split   predicted ids per GT identity  (1.0 = each person kept one id)
  merge   GT identities per predicted id (1.0 = no id ever covered two people)
Both count an id only for the matches it holds for >= --min-frames frames.

--person-path-22: the same GT/prediction filtering as evaluate.py (class 1 GT only; predictions in
class-13 ignore regions or matched to distractor classes dropped), and an absence counts as a
re-entry gap only when an annotated frame lies strictly inside it, as in evaluate.py's ReID.

Usage: id_diagnostics.py --gt GT --trackers TRK --names a b [--gap 30 | --gap-seconds 1]
                         [--filter-unannotated] [--person-path-22] [--bins 1 2 5 10 30] [--csv out.csv]
"""
import argparse
import bisect
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import (IMG_FULL, filter_pp22, filter_unannotated, frame_rate, load_mot,  # noqa: E402
                      load_pp22_gt, match_frame, seq_length)


def analyse(gt, pr, length, gap, fps, bins, min_frames, annotated=None):
    last = {}                     # gt id -> (frame, pred id) of its last match
    owners = defaultdict(set)     # pred id -> gt ids it has been matched to
    events = []                   # (gap seconds, outcome)
    cont = Counter()
    pairs = Counter()             # (gt, pred) -> matched frames
    for f in range(1, length + 1):
        for gid, pid in match_frame(gt.get(f, []), pr.get(f, [])):
            pairs[gid, pid] += 1
            if gid in last:
                f0, p0 = last[gid]
                if pid == p0:
                    out = "recovered"
                elif owners[pid] - {gid}:
                    out = "swap"
                else:
                    out = "new"
                inside = annotated is None or \
                    bisect.bisect_right(annotated, f0) < bisect.bisect_left(annotated, f)
                if f - f0 > gap and inside:
                    events.append(((f - f0) / fps, out))
                elif out != "recovered":
                    cont[out] += 1
            owners[pid].add(gid)
            last[gid] = (f, pid)
    kept = {k: n for k, n in pairs.items() if n >= min_frames}
    per_gt, per_pr = defaultdict(set), defaultdict(set)
    w_gt, w_pr = Counter(), Counter()
    for (g, p), n in kept.items():
        per_gt[g].add(p), per_pr[p].add(g)
        w_gt[g] += n
        w_pr[p] += n
    return events, cont, per_gt, per_pr, w_gt, w_pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--trackers", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--filter-unannotated", action="store_true")
    ap.add_argument("--person-path-22", action="store_true")
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--gap-seconds", type=float)
    ap.add_argument("--bins", type=float, nargs="+", default=[1, 2, 5, 10, 30],
                    help="lower edges of the gap-length bins, seconds")
    ap.add_argument("--min-frames", type=int, default=10)
    ap.add_argument("--csv")
    a = ap.parse_args()

    seqs = a.seqs or sorted(s for s in os.listdir(a.gt) if os.path.isdir(os.path.join(a.gt, s, "gt")))
    if a.person_path_22:
        pp = {s: load_pp22_gt(os.path.join(a.gt, s, "gt", "gt.txt")) for s in seqs}
        gts = {s: v[0] for s, v in pp.items()}
    else:
        gts = {s: load_mot(os.path.join(a.gt, s, "gt", "gt.txt"), gt=True) for s in seqs}
    edges = sorted(a.bins)
    bin_names = [f"{lo:g}-{hi:g}s" for lo, hi in zip(edges, edges[1:])] + [f">={edges[-1]:g}s"]

    def bin_of(sec):
        k = 0
        while k + 1 < len(edges) and sec >= edges[k + 1]:
            k += 1
        return k

    rows = []
    hdr = (f"{'tracker':20s}{'events':>7s}{'recov%':>7s}{'new%':>6s}{'swap%':>6s}"
           f"{'swIDs':>6s}{'new':>5s}{'swap':>5s}{'split':>6s}{'merge':>6s}   recovered% by gap (events)")
    print(hdr)
    for n in a.names:
        ev, cont = [], Counter()
        split_num = merge_num = split_den = merge_den = 0
        for s in seqs:
            gt = gts[s]
            pr = load_mot(os.path.join(a.trackers, n, s + ".txt"))
            if a.filter_unannotated:
                pr = filter_unannotated(gt, pr)
            ann = None
            if a.person_path_22:
                _, distr, ign = pp[s]
                pr = filter_pp22(pr, distr, ign)
                full = {f for f, regs in ign.items() if any(r[3] - r[1] >= IMG_FULL for r in regs)}
                ann = [f for f in range(1, seq_length(a.gt, s) + 1) if f not in full]
            fps = frame_rate(a.gt, s)
            g = round(a.gap_seconds * fps) if a.gap_seconds else a.gap
            e, c, per_gt, per_pr, w_gt, w_pr = analyse(gt, pr, seq_length(a.gt, s), g, fps, edges, a.min_frames, ann)
            ev += e
            cont += c
            split_num += sum(len(per_gt[k]) * w for k, w in w_gt.items())
            split_den += sum(w_gt.values())
            merge_num += sum(len(per_pr[k]) * w for k, w in w_pr.items())
            merge_den += sum(w_pr.values())
        oc = Counter(o for _, o in ev)
        tot = len(ev)
        pct = lambda x: 100.0 * x / tot if tot else float("nan")
        byb = [[0, 0] for _ in bin_names]
        for sec, o in ev:
            b = byb[bin_of(sec)]
            b[0] += 1
            b[1] += o == "recovered"
        split = split_num / split_den if split_den else float("nan")
        merge = merge_num / merge_den if merge_den else float("nan")
        cells = "  ".join(f"{bn} {100.0 * r / t:5.1f} ({t})" if t else f"{bn}   -  (0)"
                          for bn, (t, r) in zip(bin_names, byb))
        print(f"{n:20s}{tot:7d}{pct(oc['recovered']):7.1f}{pct(oc['new']):6.1f}{pct(oc['swap']):6.1f}"
              f"{cont['new'] + cont['swap']:6d}{cont['new']:5d}{cont['swap']:5d}{split:6.2f}{merge:6.2f}   {cells}")
        rows.append([n, tot, oc["recovered"], oc["new"], oc["swap"], cont["new"], cont["swap"], split, merge]
                    + [x for t, r in byb for x in (t, r)])
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("tracker,events,recovered,new,swap,cont_new,cont_swap,split,merge,"
                    + ",".join(f"ev_{b},rec_{b}" for b in bin_names) + "\n")
            for r in rows:
                f.write(",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) + "\n")


if __name__ == "__main__":
    main()
