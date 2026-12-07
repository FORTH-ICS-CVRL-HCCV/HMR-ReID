#!/bin/bash
# Illustration video + stills for one clip: textured meshes, identity boxes, per-person metrics.
#
#   scripts/make_viz.sh NAME SOURCE OUTDIR [START FRAMES [STILLS]] [-- extra renderer flags]
#
# e.g. scripts/make_viz.sh runforbus ".../image_%05d.jpg" out/viz 0 400 120,250 -- --focus 6
# Runs the renderer once with every output on (raw frames in $WORK/NAME/, default
# results/viz_work/NAME), then make_viz.py composes OUTDIR/NAME.mp4 and OUTDIR/NAME_f<frame>_*.png.  FSB_SLOT_* / FSB_SKIN_FACE_WEIGHT pass through.
# Runs with --refined-pose (better fits, better colours); REFINED= (empty) turns it off.
# Appearance as a UV texture (--skin-texture, TEX_SIZE, default 1024); never-seen surface at
# alpha UNSEEN (default 0.25: semi-transparent; 0 = invisible).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${FSB_REPO:-$(cd "$HERE/../dependencies/SAM3DBody-cpp" && pwd)}"
NAME=$1; SRC=$2; OUT=$3; shift 3
START=0; FRAMES=-1; STILLS=""
[ $# -gt 0 ] && [ "$1" != "--" ] && { START=$1; shift; }
[ $# -gt 0 ] && [ "$1" != "--" ] && { FRAMES=$1; shift; }
[ $# -gt 0 ] && [ "$1" != "--" ] && { STILLS=$1; shift; }
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")
PY=${PY:-$HERE/../dependencies/venv_boxmot/bin/python}
BIN=${BIN:-$REPO/build/fast_sam_3dbody_render}

WORK=${WORK:-$HERE/../results/viz_work}
R="$WORK/$NAME"; mkdir -p "$R" "$OUT"
# absolute paths: the renderer runs from the runtime's folder
R=$(cd "$R" && pwd); OUT=$(cd "$OUT" && pwd)
case "$SRC" in /*|[0-9]) ;; *) SRC="$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")" ;; esac
rm -f "$R"/overlay_*.jpg "$R"/turntable_*.jpg "$R"/turntable_*.png
cd "$REPO"
FSB_SKIN_MATCH_DEBUG=1 FSB_SKIN_TURNTABLE_PNG=1 FSB_SKIN_TURNTABLE_SPLIT=1 "$BIN" --from "$SRC" --onnx-dir ./onnx --gguf ./onnx/pipeline.gguf \
    --yolo ./onnx/yolo.onnx --mesh ./onnx/body_mesh.tri --lbs onnx/body_model.lbs --headless \
    --start "$START" --frames "$FRAMES" ${REFINED---refined-pose} \
    --skin-color --skin-color-mirror --transparency 0 \
    --skin-texture "${TEX_SIZE:-1024}" --skin-texture-unseen "${UNSEEN:-0.25}" \
    --save-frames "$R/overlay_" --skin-turntable "$R/turntable_" \
    --track-out "$R/track.txt" --pose-out "$R/pose.bin" "${EXTRA[@]}" > "$R/render.log" 2>&1 \
    || { echo "renderer failed, see $R/render.log"; exit 1; }
env -u LD_LIBRARY_PATH "$PY" -I "$HERE/../src/tools/make_viz.py" "$R" "$OUT/$NAME.mp4" --source "$SRC" \
    --start "$START" --stills "$STILLS"
