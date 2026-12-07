#!/bin/bash
# Discrepancy-distribution runs (FSB_SKIN_MATCH_DEBUG=1 logs + --track-out) on a few sequences of
# 3DPW and DanceTrack, then discrepancy_hist.py per dataset.
#
#   scripts/run_hist.sh DATA OUT VENV [WAIT_PID]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${FSB_REPO:-$(cd "$HERE/../dependencies/SAM3DBody-cpp" && pwd)}"
DATA=$1; OUT=$2; VENV=$3; WAIT=${4:-}
if [ -n "$WAIT" ]; then
    while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
fi
BIN=${BIN:-$REPO/build/fast_sam_3dbody_render}
PY=(env -u LD_LIBRARY_PATH "$VENV/bin/python" -I)
mkdir -p "$OUT"
cd "$REPO"
FIXED=(--onnx-dir ./onnx --gguf ./onnx/pipeline.gguf --yolo ./onnx/yolo.onnx
       --mesh ./onnx/body_mesh.tri --lbs onnx/body_model.lbs --headless)

one() {   # one NAME SOURCE
    [ -s "$OUT/$1.txt" ] && return
    FSB_SKIN_MATCH_DEBUG=1 "$BIN" --from "$2" "${FIXED[@]}" --track-out "$OUT/$1.part" > "$OUT/$1.log" 2>&1 \
        && mv "$OUT/$1.part" "$OUT/$1.txt" && echo "[hist] $1 done"
}

P3=(downtown_crossStreets_00 downtown_warmWelcome_00 downtown_runForBus_00 office_phoneCall_00)
PD=(dancetrack0043 dancetrack0026 dancetrack0018 dancetrack0090)
for s in "${P3[@]}"; do one "$s" "$DATA/3DPW/imageFiles/$s/image_%05d.jpg"; done
for s in "${PD[@]}"; do one "$s" "$DATA/DanceTrack/val/$s/img1/%08d.jpg"; done

args=(); for s in "${P3[@]}"; do [ -s "$OUT/$s.txt" ] && args+=(--seq "$s" "$OUT/$s.log" "$OUT/$s.txt"); done
"${PY[@]}" "$HERE/../src/tools/discrepancy_hist.py" --gt "$DATA/3DPW/mot/3DPW-test" "${args[@]}" \
    --out "$OUT/hist_3dpw.pdf" --csv "$OUT/hist_3dpw.csv" | tee "$OUT/hist_3dpw.txt"
args=(); for s in "${PD[@]}"; do [ -s "$OUT/$s.txt" ] && args+=(--seq "$s" "$OUT/$s.log" "$OUT/$s.txt"); done
"${PY[@]}" "$HERE/../src/tools/discrepancy_hist.py" --gt "$DATA/DanceTrack/val" "${args[@]}" \
    --out "$OUT/hist_dancetrack.pdf" --csv "$OUT/hist_dancetrack.csv" | tee "$OUT/hist_dancetrack.txt"
