#!/usr/bin/env python3
"""Benchmark CSVs -> LaTeX table rows and the gating trade-off figure for the paper.

    make_tables.py RESULTS PAPER_DIR [--best VARIANT]

Reads RESULTS/{3dpw,dancetrack}.csv (evaluate.py) and RESULTS/focus/*.csv (focus_eval.py).
Writes PAPER_DIR/tables/{3dpw,dancetrack,gating}.tex (rows only, \\input into the tables) and
PAPER_DIR/figures/gating.pdf.  Missing inputs are skipped.
With RESULTS/<ds>_consolidated.csv (and optionally <ds>_followup.csv) present, the main tables
show the baselines, Ours-IoU (c_iou), Ours-GPU (c_gpu) and Ours-full (--best), and
tables/ablation.tex gets one row per c_* / f_* variant (DanceTrack | 3DPW).
"""
import csv
import glob
import math
import os
import sys
import argparse

NAMES = {
    "ours_gpu": r"Ours-GPU", "ours_best": r"Ours-full", "ours_cpu": r"Ours-CPU", "ours_none": r"Ours-IoU",
    "bytetrack": "ByteTrack", "ocsort": "OC-SORT", "botsort": "BoT-SORT",
    "botsort_long": "BoT-SORT-long", "strongsort": "StrongSORT", "deepocsort": "Deep OC-SORT",
}
ORDER = ["bytetrack", "ocsort", "botsort", "botsort_long", "strongsort", "deepocsort",
         "ours_none", "ours_cpu", "ours_gpu"]
# consolidated / follow-up variants (run_consolidated.sh, run_followup.sh)
VARIANT_NAMES = {
    "c_iou": "Box overlap only", "c_gpu": "+ appearance (GPU)",
    "c_gpu_crm": "+ confirmed re-entry", "c_gpu_crm_mo": "+ confirmed re-entry, motion",
    "c_gpu_crm_face": "+ confirmed re-entry, head $\\times$3",
    "c_tex_crm": "texture, confirmed re-entry",
    "c_cpu_crm": "CPU, confirmed re-entry", "c_cpu_crm_gain": "CPU, + illumination gain",
    "c_cpu_crm_ge": "CPU, + gain, evidence", "c_cpu_crm_ge_mo": "CPU, + gain, evidence, motion",
    "f_best_pos": "+ 3D proximity", "f_best_pv": "+ 3D proximity, speed limit",
    "f_best_pv_retro": "+ 3D cues, retroactive relabelling",
    "f_best_stale": "+ dormant-slot abstention", "f_best_merge": "+ offline merge",
    "f_best_pv_merge": "+ 3D cues, offline merge",
    "f_iou_merge10": "Box overlap + offline merge",
    "f_final_cpu": "F1: CPU, gain, evid., 3D cues, retro",
    "f_final_tex": "F2: texture, confirmed, 3D cues, retro",
}
# in the text instead of the table (page limit)
ABLATION_SKIP = {"c_gpu_crm_face", "c_cpu_crm_ge", "f_best_pv"}
APPEARANCE = {"botsort", "botsort_long", "strongsort", "deepocsort"}
TABLE_MIN_S = 3      # gating table rows from this sensitivity up
COLS = [("HOTA", True), ("AssA", True), ("DetA", True), ("IDF1", True), ("MOTA", True), ("IDSW", False)]
CLIP_NAMES = {"pan_haggling1": "Panoptic haggling1", "pan_haggling_b1": "Panoptic haggling\\_b1",
              "pan_ultimatum1": "Panoptic ultimatum1", "dt_0004": "DanceTrack 0004",
              "dt_0043": "DanceTrack 0043"}


def tracking_table(path, out, best=None):
    rows = {r["tracker"]: r for r in csv.DictReader(open(path))}
    order = ORDER
    fu = path.replace("_consolidated.csv", "_followup.csv")
    if fu != path and os.path.exists(fu):   # follow-up pass: same detections (identical box-only rows)
        for r in csv.DictReader(open(fu)):
            rows.setdefault(r["tracker"], r)
    if "c_iou" in rows:       # consolidated benchmark
        rows["ours_none"], rows["ours_gpu"] = rows["c_iou"], rows["c_gpu"]
        order = ORDER[:6] + ["ours_none", "ours_gpu"]
        if best:
            rows["ours_best"] = rows[best]
            order.append("ours_best")
    reid_col = [k for k in next(iter(rows.values())) if k.startswith("ReID@")][0]
    # Bold the best PRINTED value (rounded as shown), so rows that tie after
    # rounding are all bold.
    def shown(c, v):
        return round(v) if c == "IDSW" else round(v, 1)
    best = {}
    for c, hi in COLS + [(reid_col, True)]:
        vals = [shown(c, float(rows[n][c])) for n in order if n in rows and not math.isnan(float(rows[n][c]))]
        best[c] = max(vals) if hi else min(vals)
    lines = []
    for n in order:
        if n not in rows:
            continue
        if n == "ours_none":
            lines.append(r"\midrule")
        r = rows[n]
        cells = []
        for c, _ in COLS + [(reid_col, True)]:
            v = float(r[c])
            s = "--" if math.isnan(v) else (f"{v:.0f}" if c == "IDSW" else f"{v:.1f}")
            if c == reid_col and not math.isnan(v):
                s += f" ({int(float(r['gap_events']))})"
            if not math.isnan(v) and shown(c, v) == best[c]:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        tag = r"$^\dagger$" if n in APPEARANCE else ""
        lines.append(NAMES[n] + tag + " & " + " & ".join(cells) + r" \\")
    open(out, "w").write("\n".join(lines) + "\n")


def ablation_table(res, out):
    """One row per c_* / f_* variant: DanceTrack HOTA AssA IDSW ReID FalseReID | 3DPW HOTA IDF1 ReID."""
    data = {}
    for ds in ("dancetrack", "3dpw"):
        for kind in ("consolidated", "followup"):
            p = os.path.join(res, f"{ds}_{kind}.csv")
            if os.path.exists(p):
                for r in csv.DictReader(open(p)):
                    if r["tracker"] in VARIANT_NAMES:
                        data.setdefault(r["tracker"], {})[ds] = r
    if not data:
        return
    cols = [("dancetrack", "HOTA", 1), ("dancetrack", "AssA", 1), ("dancetrack", "IDSW", 0),
            ("dancetrack", "ReID@20", 1), ("dancetrack", "FalseReID", -1),
            ("3dpw", "HOTA", 1), ("3dpw", "IDF1", 1), ("3dpw", "ReID@30", 1)]
    def val(n, ds, c):
        r = data[n].get(ds)
        if c == "FalseReID" and r and "FalseReID_settled" in r:   # the identity held over the first second
            c = "FalseReID_settled"
        return float(r[c]) if r and c in r and r[c] not in ("", "nan") else float("nan")
    def shown(c, v):
        return round(v) if c == "IDSW" else round(v, 1)
    names = [n for n in VARIANT_NAMES if n in data and n not in ABLATION_SKIP]
    best = {}
    for ds, c, hi in cols:
        v = [shown(c, val(n, ds, c)) for n in names if not math.isnan(val(n, ds, c))]
        if v:
            best[(ds, c)] = max(v) if hi == 1 else min(v)
    lines, prev = [], None
    for n in names:
        if prev and n[0] != prev[0]:
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{9}{@{}l}{\emph{Follow-up pass; ``+'' on top of CPU, + gain, evidence, motion:}} \\")
        prev = n
        cells = []
        for ds, c, _ in cols:
            v = val(n, ds, c)
            s = "--" if math.isnan(v) else (f"{v:.0f}" if c == "IDSW" else f"{v:.1f}")
            if not math.isnan(v) and shown(c, v) == best.get((ds, c)):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        lines.append(VARIANT_NAMES[n] + " & " + " & ".join(cells) + r" \\")
    open(out, "w").write("\n".join(lines) + "\n")


def gating(focus_dir, out_tex, out_pdf):
    clips = sorted(glob.glob(os.path.join(focus_dir, "*.csv")))
    if not clips:
        return
    series, table = {}, {}   # table: (group, cue, S) -> list of per-clip rows
    for path in clips:
        clip = os.path.splitext(os.path.basename(path))[0]
        group = "Panoptic" if clip.startswith("pan_") else "DanceTrack"
        for r in csv.DictReader(open(path)):
            cue, s = r["run"].split("_")
            # x: share of person-frames served from a retained solution (hardware-independent)
            series.setdefault((clip, cue), []).append((float(r["retained%"]), float(r["MPJPE"]), s))
            if float(s) >= TABLE_MIN_S:     # S=1.5 retains (almost) nothing: figure only
                table.setdefault((group, cue, float(s)), []).append(r)
    # one row per dataset, cue and sensitivity: the mean over that dataset's clips
    lines = []
    for group in ("Panoptic", "DanceTrack"):
        keys = sorted(k for k in table if k[0] == group)
        if not keys:
            continue
        n = len(table[keys[0]])
        if lines:
            lines.append(r"\midrule")
        first = True
        for _, cue, s in sorted(keys, key=lambda k: (k[1] != "box", k[2])):
            rows = table[(group, cue, s)]
            m = lambda c: sum(float(r[c]) for r in rows) / len(rows)
            label = f"{group} ({n})" if first else ""
            first = False
            lines.append(f"{label} & {'Box' if cue == 'box' else 'Silhouette'}, {s:g} & "
                         f"{m('retained%'):.1f} & {m('ms/frame'):.0f} & "
                         f"{m('speedup'):.2f}$\\times$ & {m('MPJPE'):.1f} & "
                         f"{m('camMM'):.1f} & {m('px'):.1f} \\\\")
    open(out_tex, "w").write("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    groups = [("Panoptic", [c for c in {k[0] for k in series} if c.startswith("pan_")]),
              ("DanceTrack", [c for c in {k[0] for k in series} if c.startswith("dt_")])]
    groups = [g for g in groups if g[1]]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.3 * len(groups), 2.4), squeeze=False)
    style = {"box": ("#eb6834", "s", "box cue"), "sil": ("#2a78d6", "o", "silhouette cue")}
    for ax, (title, cl) in zip(axes[0], groups):
        for cue in ("box", "sil"):
            col, mk, lab = style[cue]
            # pool clips of the group: mean speed-up and mean MPJPE per sensitivity
            by_s = {}
            for c in cl:
                for sp, mp, s in series.get((c, cue), []):
                    by_s.setdefault(float(s), []).append((sp, mp))
            pts = sorted((sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v), s)
                         for s, v in by_s.items())
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, marker=mk, ms=5,
                    label=lab, markeredgecolor="white", markeredgewidth=0.8)
            for x, y, s in pts:
                if s < 6:      # the low end is crowded; the curve's shape says enough there
                    continue
                off = (6, -9) if cue == "box" else (-30, 5)
                ax.annotate(f"S={s:g}", (x, y), textcoords="offset points", xytext=off,
                            fontsize=6.5, color=col)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("person-frames retained (%)")
        ax.set_ylabel("MPJPE vs ungated (mm)")
        ax.grid(True, color="#e5e5e5", lw=0.6)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_pdf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("paper")
    ap.add_argument("--best", help="variant shown as Ours-full (consolidated CSVs)")
    ap.add_argument("--focus-dir", default="focus", help="gating CSVs, relative to RESULTS")
    a = ap.parse_args()
    res, paper = a.results, a.paper
    os.makedirs(os.path.join(paper, "tables"), exist_ok=True)
    os.makedirs(os.path.join(paper, "figures"), exist_ok=True)
    for ds in ("3dpw", "dancetrack"):
        p = os.path.join(res, ds + "_consolidated.csv")
        if not os.path.exists(p):
            p = os.path.join(res, ds + ".csv")
        if os.path.exists(p):
            tracking_table(p, os.path.join(paper, "tables", ds + ".tex"), a.best)
            print("wrote", ds, "from", os.path.basename(p))
    ablation_table(res, os.path.join(paper, "tables", "ablation.tex"))
    gating(os.path.join(res, a.focus_dir), os.path.join(paper, "tables", "gating.tex"),
           os.path.join(paper, "figures", "gating.pdf"))


if __name__ == "__main__":
    main()
