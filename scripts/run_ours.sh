#!/bin/bash
# Run our pipeline's person slots over every sequence of a dataset, all association modes in
# ONE inference pass (--track-out for gpu, --track-shadow for cpu and none).
#
#   scripts/run_ours.sh 3dpw       DATA_ROOT OUT [-- extra renderer flags]
#   scripts/run_ours.sh dancetrack DATA_ROOT OUT [-- extra renderer flags]
#
# Writes OUT/ours_{gpu,cpu,none}/<seq>.txt in MOT format (gpu/cpu: box overlap + appearance
# scored on the GPU / CPU; none: box overlap only).  Finished sequences are skipped, so an
# interrupted run resumes.  SEQS="a b" limits the sequences.  FSB_SLOT_* variables pass through
# (parameter sweeps; use a different OUT per setting).
# 3DPW: DATA_ROOT holds imageFiles/ and sequenceFiles/ (test split); DanceTrack: the val/ folder.
set -u
REPO="${FSB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../dependencies/SAM3DBody-cpp" && pwd)}"
DS=$1; ROOT=$2; OUT=$3; shift 3
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")

case "$DS" in
    3dpw)       ALL=$(ls "$ROOT/sequenceFiles/test" | sed 's/\.pkl$//')
                pattern() { echo "$ROOT/imageFiles/$1/image_%05d.jpg"; } ;;
    dancetrack) ALL=$(ls "$ROOT")
                pattern() { echo "$ROOT/$1/img1/%08d.jpg"; } ;;
    *) echo "unknown dataset $DS" >&2; exit 1 ;;
esac

mkdir -p "$OUT/ours_gpu" "$OUT/ours_cpu" "$OUT/ours_none" "$OUT/logs"
for s in ${SEQS:-$ALL}; do
    [ -s "$OUT/ours_gpu/$s.txt" ] && [ -s "$OUT/ours_cpu/$s.txt" ] && [ -s "$OUT/ours_none/$s.txt" ] && continue
    t0=$(date +%s)
    if "$REPO/scripts/video.sh" --from "$(pattern "$s")" --headless --skin-match gpu \
           --track-out "$OUT/ours_gpu/$s.part" \
           --track-shadow cpu "$OUT/ours_cpu/$s.part" \
           --track-shadow none "$OUT/ours_none/$s.part" \
           "${EXTRA[@]}" > "$OUT/logs/$s.log" 2>&1; then
        for m in gpu cpu none; do mv "$OUT/ours_$m/$s.part" "$OUT/ours_$m/$s.txt"; done
        echo "[ours] $s: $(wc -l < "$OUT/ours_gpu/$s.txt") boxes, $(( $(date +%s) - t0 )) s"
    else
        echo "[ours] $s: FAILED (see $OUT/logs/$s.log)"
    fi
done
