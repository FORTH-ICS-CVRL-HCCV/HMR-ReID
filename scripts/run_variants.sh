#!/bin/bash
# Association variants of our person slots, all from ONE inference pass per sequence:
# the main slots (plain GPU appearance, as ours_gpu but with the multi-pass GPU scorer) plus
# --track-shadow variants with re-entry confirmation, the motion prior and head weighting.
#
#   scripts/run_variants.sh 3dpw|dancetrack DATA_ROOT OUT
#
# Writes OUT/<variant>/<seq>.txt; finished sequences are skipped.  SEQS="a b" limits them.
set -u
REPO="${FSB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../dependencies/SAM3DBody-cpp" && pwd)}"
DS=$1; ROOT=$2; OUT=$3
case "$DS" in
    3dpw)       ALL=$(ls "$ROOT/sequenceFiles/test" | sed 's/\.pkl$//')
                pattern() { echo "$ROOT/imageFiles/$1/image_%05d.jpg"; } ;;
    dancetrack) ALL=$(ls "$ROOT")
                pattern() { echo "$ROOT/$1/img1/%08d.jpg"; } ;;
    *) echo "unknown dataset $DS" >&2; exit 1 ;;
esac

# name | --track-shadow spec ("" = the main slots)
VARIANTS=(
  "v_gpu|"
  "v_gpu_conf|gpu,confirm=3"
  "v_gpu_motion|gpu,motion=1"
  "v_gpu_conf_motion|gpu,confirm=3,motion=1"
  "v_gpu_face|gpu,face=3"
  "v_gpu_all|gpu,confirm=3,motion=1,face=3"
  "v_gpu_all5|gpu,confirm=5,motion=1,face=3"
  "v_iou_motion|none,motion=1"
)
mkdir -p "$OUT/logs_variants"
for v in "${VARIANTS[@]}"; do mkdir -p "$OUT/${v%%|*}"; done

for s in ${SEQS:-$ALL}; do
    done_all=1
    for v in "${VARIANTS[@]}"; do [ -s "$OUT/${v%%|*}/$s.txt" ] || done_all=0; done
    [ $done_all = 1 ] && continue
    args=()
    for v in "${VARIANTS[@]}"; do
        name=${v%%|*}; spec=${v#*|}
        if [ -z "$spec" ]; then args+=(--track-out "$OUT/$name/$s.part")
        else args+=(--track-shadow "$spec" "$OUT/$name/$s.part"); fi
    done
    t0=$(date +%s)
    if "$REPO/scripts/video.sh" --from "$(pattern "$s")" --headless --skin-match gpu "${args[@]}" \
           > "$OUT/logs_variants/$s.log" 2>&1; then
        for v in "${VARIANTS[@]}"; do mv "$OUT/${v%%|*}/$s.part" "$OUT/${v%%|*}/$s.txt"; done
        echo "[variants] $s: $(( $(date +%s) - t0 )) s"
    else
        echo "[variants] $s: FAILED (see $OUT/logs_variants/$s.log)"
    fi
done
