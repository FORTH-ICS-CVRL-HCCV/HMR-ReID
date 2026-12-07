#!/bin/bash
# Track the people in one video (or a webcam) with the paper's configurations, show it live,
# and write every configuration's tracks as CSV.
#
#   scripts/demo.sh INPUT [OUTDIR]
#
# INPUT   a video file, an image sequence pattern (e.g. "frames/%06d.jpg"), or 0 for the webcam
# OUTDIR  default results/demo/<input name>
#
# Live view (unless HEADLESS=1): the video with every person's mesh drawn in their accumulated
# colours, and a second window with each person's avatar as it builds up.  Close the window to stop.
#
# Writes OUTDIR/tracks_<configuration>.csv for every configuration in scripts/variants.sh
# (ours_iou, ours_gpu, f1, ours_full, ours_open), one row per person and frame:
#     frame,id,x,y,w,h,score,-1,-1,-1      (MOTChallenge; 1-based frame and id, box in pixels)
# plus OUTDIR/poses.bin (3D skeleton per person and frame) and OUTDIR/run.log.
#
# Environment:
#   HEADLESS=1   no windows (servers; needs an OpenGL context, e.g. vglrun -d egl0 + Xvfb)
#   VIZ=1        afterwards also render OUTDIR/<name>.mp4 with identity boxes, textured meshes and
#                avatars (scripts/make_viz.sh; a second, offline pass)
#   START, FRAMES  process only FRAMES frames from frame START (default: all)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${FSB_REPO:-$HERE/../dependencies/SAM3DBody-cpp}"
INPUT=${1:?usage: scripts/demo.sh INPUT [OUTDIR]}
case "$INPUT" in
    0)   NAME=webcam ;;
    *%*) NAME=$(basename "$(dirname "$INPUT")") ;;      # image sequence: name of its folder
    *)   NAME=$(basename "${INPUT%.*}") ;;
esac
OUT=${2:-$HERE/../results/demo/$NAME}
source "$HERE/variants.sh"
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
case "$INPUT" in /*|[0-9]) ;; *) INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")" ;; esac

# the main slots run Ours-full (the live view follows it); every configuration is also a shadow
export FSB_SLOT_CONFIRM=3 FSB_SLOT_REID_CONFIRM=0.35 FSB_SLOT_MARGIN=0.1 FSB_SLOT_POS3D=0.5 \
       FSB_SLOT_VMAX=8 FSB_SLOT_MOTION=0
args=(); for k in "${!NAMES[@]}"; do args+=(--track-shadow "${SPECS[$k]}" "$OUT/tracks_${NAMES[$k]}.csv"); done
win=(); [ -n "${START:-}" ] && win+=(--start "$START"); [ -n "${FRAMES:-}" ] && win+=(--frames "$FRAMES")
view=(); [ "${HEADLESS:-0}" = 1 ] && view=(--headless)

echo "[demo] $INPUT -> $OUT"
FSB_SKIN_MATCH_DEBUG=1 "$REPO/scripts/video.sh" --from "$INPUT" "${view[@]}" "${win[@]}" \
    --skin-color --skin-match gpu_tex --skin-color-mirror \
    --pose-out "$OUT/poses.bin" "${args[@]}" > "$OUT/run.log" 2>&1
status=$?
[ $status -ne 0 ] && echo "[demo] the renderer exited with $status, see $OUT/run.log"
for n in "${NAMES[@]}"; do
    [ -s "$OUT/tracks_$n.csv" ] && echo "[demo] $n: $(cut -d, -f2 "$OUT/tracks_$n.csv" | sort -u | wc -l) identities in $OUT/tracks_$n.csv"
done

if [ "${VIZ:-0}" = 1 ] && [ "$INPUT" != 0 ]; then
    echo "[demo] rendering $OUT/$NAME.mp4"
    "$HERE/make_viz.sh" "$NAME" "$INPUT" "$OUT" "${START:-0}" "${FRAMES:--1}"
fi
