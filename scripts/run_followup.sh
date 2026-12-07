#!/bin/bash
# Follow-up variants (3D cues, colour space, offline merge) around BASE, ONE inference pass per sequence:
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
  "f_iou|"
  "f_best|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1}"
  "f_best_pos|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},pos3d=0.5"
  "f_best_vmax|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},vmax=8"
  "f_best_pv|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},pos3d=0.5,vmax=8"
  "f_best_lum|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},lum=0.3"
  "f_best_merge|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},merge=0.10"
  "f_iou_merge08|none,merge=0.08"
  "f_iou_merge10|none,merge=0.10"
  "f_iou_merge12|none,merge=0.12"
  "f_tex_pv|gpu_tex,confirm=3,rc=0.35,margin=0.1,pos3d=0.5,vmax=8"
  "f_ge_pv|cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,pos3d=0.5,vmax=8"
  "f_best_pv_retro|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},pos3d=0.5,vmax=8,retro=1"
  "f_final_cpu|cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,pos3d=0.5,vmax=8,retro=1"
  "f_final_tex|gpu_tex,confirm=3,rc=0.35,margin=0.1,pos3d=0.5,vmax=8,retro=1"
  "f_best_stale|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},stale=30"
  "f_best_pv_merge|${BASE:-cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,motion=1},pos3d=0.5,vmax=8,merge=0.10"
)
mkdir -p "$OUT/logs_followup"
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
    if "$REPO/scripts/video.sh" --from "$(pattern "$s")" --headless --skin-match none "${args[@]}" \
           > "$OUT/logs_followup/$s.log" 2>&1; then
        for v in "${VARIANTS[@]}"; do mv "$OUT/${v%%|*}/$s.part" "$OUT/${v%%|*}/$s.txt"; done
        echo "[variants] $s: $(( $(date +%s) - t0 )) s"
    else
        echo "[variants] $s: FAILED (see $OUT/logs_followup/$s.log)"
    fi
done
