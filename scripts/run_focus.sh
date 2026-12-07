#!/bin/bash
# --focus compute/accuracy trade-off on one clip: a full reference run plus gated runs with the
# box cue (plain --focus) and the silhouette cue (--skin-color --focus) at several sensitivities.
#
#   scripts/run_focus.sh NAME SOURCE OUT [START FRAMES]
#
# SOURCE is a video file or an image-sequence pattern.  Writes OUT/NAME/<run>.pose and .log;
# finished runs are skipped.  BIN (default ./build/fast_sam_3dbody_render) and
# SENS (default "1.5 3 6 12") override.  Then: src/tools/focus_eval.py.
set -u
REPO="${FSB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../dependencies/SAM3DBody-cpp" && pwd)}"
NAME=$1; SRC=$2; OUT=$3; START=${4:-0}; FRAMES=${5:--1}
BIN=${BIN:-./build/fast_sam_3dbody_render}
SENS=${SENS:-"1.5 3 6 12"}
cd "$REPO"
D="$OUT/$NAME"; mkdir -p "$D"
FIXED=(--onnx-dir ./onnx --gguf ./onnx/pipeline.gguf --yolo ./onnx/yolo.onnx
       --mesh ./onnx/body_mesh.tri --lbs onnx/body_model.lbs --headless
       --start "$START" --frames "$FRAMES")

run() {   # run NAME flags...
    local r=$1; shift
    [ -s "$D/$r.pose" ] && return
    local t0=$(date +%s)
    if "$BIN" --from "$SRC" "${FIXED[@]}" --pose-out "$D/$r.pose.part" "$@" > "$D/$r.log" 2>&1; then
        mv "$D/$r.pose.part" "$D/$r.pose"
        echo "[focus] $NAME/$r: $(( $(date +%s) - t0 )) s"
    else
        echo "[focus] $NAME/$r: FAILED (see $D/$r.log)"
    fi
}

run full --skin-color
for s in $SENS; do
    run "box_$s" --focus "$s"
    run "sil_$s" --skin-color --focus "$s"
done
