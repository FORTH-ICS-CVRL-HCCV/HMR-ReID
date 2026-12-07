#!/bin/bash
# Tracking runs of the paper: one inference pass per sequence, every configuration of
# scripts/variants.sh written as its own MOT file, then evaluate.py (HOTA, IDF1, ReID@gap, FalseReID).
#
#   scripts/run_paper.sh 3dpw|dancetrack|panoptic|personpath22 DATA OUT
#
# DATA layout (see README.md):
#   3dpw          DATA/imageFiles/<seq>/image_%05d.jpg, DATA/sequenceFiles/test/<seq>.pkl,
#                 ground truth from src/tools/prepare_3dpw.py DATA DATA/mot
#   dancetrack    DATA/val/<seq>/img1/%08d.jpg + gt (MOTChallenge layout, as distributed)
#   panoptic      DATA/<session>_hd_00_00.mp4, ground truth from src/tools/prepare_panoptic.py
#                 (OUT = DATA/mot); each session runs over its annotated frame window
#   personpath22  DATA/raw_data/<video>.mp4, ground truth in MOT layout in DATA/mot/<video>,
#                 videos of scripts/personpath22_subset.txt (median GT box height >= 200 px)
# Finished sequences are skipped; SEQS="a b" limits them.  FSB_REPO overrides the runtime location.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${FSB_REPO:-$HERE/../dependencies/SAM3DBody-cpp}"
EVAL="$HERE/../src/tools"
PY="${PY:-$HERE/../dependencies/venv_eval/bin/python}"
DS=$1; DATA=$2; OUT=$3
source "$HERE/variants.sh"
EXTRA=(); GTARGS=()
case "$DS" in
  3dpw)         ALL=$(ls "$DATA/sequenceFiles/test" | sed 's/\.pkl$//'); GT="$DATA/mot/3DPW-test"
                src() { echo "$DATA/imageFiles/$1/image_%05d.jpg"; }
                GTARGS=(--filter-unannotated --gap 30) ;;
  dancetrack)   ALL=$(ls "$DATA/val"); GT="$DATA/val"
                src() { echo "$DATA/val/$1/img1/%08d.jpg"; }
                GTARGS=(--gap 20) ;;
  panoptic)     GT="$DATA/mot/Panoptic-00_00"; ALL=$(ls "$GT")
                src() { echo "$DATA/${1}_hd_00_00.mp4"; }
                GTARGS=(--gap 30) ;;
  personpath22) ALL=$(cat "$HERE/personpath22_subset.txt"); GT="$DATA/mot"
                src() { echo "$DATA/raw_data/$1"; }
                GTARGS=(--gap-seconds 1 --person-path-22) ;;
  *) echo "usage: run_paper.sh 3dpw|dancetrack|panoptic|personpath22 DATA OUT" >&2; exit 1 ;;
esac
mkdir -p "$OUT/logs"; for n in "${NAMES[@]}"; do mkdir -p "$OUT/$n"; done
for s in ${SEQS:-$ALL}; do
    done_all=1; for n in "${NAMES[@]}"; do [ -s "$OUT/$n/$s.txt" ] || done_all=0; done
    [ $done_all = 1 ] && continue
    win=()
    if [ "$DS" = panoptic ]; then      # the annotated window of the session
        lo=$(cut -d, -f1 "$GT/$s/gt/gt.txt" | sort -n | head -1); hi=$(cut -d, -f1 "$GT/$s/gt/gt.txt" | sort -n | tail -1)
        win=(--start $((lo - 1)) --frames $((hi - lo + 1)))
    fi
    args=(); for k in "${!NAMES[@]}"; do args+=(--track-shadow "${SPECS[$k]}" "$OUT/${NAMES[$k]}/$s.part"); done
    t0=$(date +%s)
    if "$REPO/scripts/video.sh" --from "$(src "$s")" --headless --skin-match gpu_tex "${win[@]}" \
           "${args[@]}" > "$OUT/logs/$s.log" 2>&1; then
        for n in "${NAMES[@]}"; do mv "$OUT/$n/$s.part" "$OUT/$n/$s.txt"; done
        echo "[run_paper] $s: $(( $(date +%s) - t0 )) s"
    else
        echo "[run_paper] $s: FAILED (see $OUT/logs/$s.log)"
    fi
done
"$PY" "$EVAL/evaluate.py" --gt "$GT" --trackers "$OUT" --names "${NAMES[@]}" "${GTARGS[@]}" --csv "$OUT/$DS.csv"
"$PY" "$EVAL/id_diagnostics.py" --gt "$GT" --trackers "$OUT" --names "${NAMES[@]}" "${GTARGS[@]}" --csv "$OUT/${DS}_diag.csv"
