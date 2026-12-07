#!/bin/bash
# Motion-gating experiments on DanceTrack and CMU Panoptic clips, then focus_eval.py per clip.
#
#   scripts/run_focus_all.sh DATA OUT VENV [WAIT_PID]
#
# WAIT_PID: wait for this process (e.g. run_all.sh) to exit first, so that timings are measured
# on an otherwise idle GPU.  Writes OUT/<clip>/*.pose|log and OUT/<clip>.csv.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA=$1; OUT=$2; VENV=$3; WAIT=${4:-}
if [ -n "$WAIT" ]; then
    while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
fi
PY=(env -u LD_LIBRARY_PATH "$VENV/bin/python" -I)

# name|source|start|frames
CLIPS=(
  "pan_haggling1|$DATA/Panoptic/160226_haggling1_hd_00_00.mp4|3600|600"
  "pan_haggling_b1|$DATA/Panoptic/170221_haggling_b1_hd_00_00.mp4|3600|600"
  "pan_ultimatum1|$DATA/Panoptic/160422_ultimatum1_hd_00_00.mp4|3600|600"
  "dt_0004|$DATA/DanceTrack/val/dancetrack0004/img1/%08d.jpg|0|600"
  "dt_0043|$DATA/DanceTrack/val/dancetrack0043/img1/%08d.jpg|0|183"
)
for c in "${CLIPS[@]}"; do
    IFS='|' read -r name src start frames <<< "$c"
    "$HERE/run_focus.sh" "$name" "$src" "$OUT" "$start" "$frames"
    D="$OUT/$name"
    args=()
    for s in ${SENS:-1.5 3 6 12}; do
        for cue in box sil; do
            [ -s "$D/${cue}_$s.pose" ] && args+=(--run "${cue}_$s" "$D/${cue}_$s.pose" "$D/${cue}_$s.log")
        done
    done
    [ -s "$D/full.pose" ] && [ ${#args[@]} -gt 0 ] && \
        "${PY[@]}" "$HERE/../src/tools/focus_eval.py" --ref "$D/full.pose" --ref-log "$D/full.log" "${args[@]}" \
            --csv "$OUT/$name.csv" | tee "$OUT/$name.txt"
done
