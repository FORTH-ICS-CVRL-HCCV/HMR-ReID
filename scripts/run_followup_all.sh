#!/bin/bash
# Follow-up benchmark: run_followup.sh on DanceTrack val and 3DPW test, then evaluate every f_*
# variant against the BoxMOT baselines (same detections) into RESULTS/<ds>_followup.csv.
#   scripts/run_followup_all.sh DATA RESULTS VENV
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA=$1; RES=$2; VENV=$3
PY=(env -u LD_LIBRARY_PATH "$VENV/bin/python" -I)
F=($(sed -n 's/^  "\(f_[a-z0-9_]*\)|.*/\1/p' "$HERE/run_followup.sh"))
B=(bytetrack ocsort botsort botsort_long strongsort deepocsort)
"$HERE/run_followup.sh" dancetrack "$DATA/DanceTrack/val" "$RES/dancetrack"
"${PY[@]}" "$HERE/../src/tools/evaluate.py" --gt "$DATA/DanceTrack/val" --trackers "$RES/dancetrack" \
    --names "${F[@]}" "${B[@]}" --gap 20 --csv "$RES/dancetrack_followup.csv"
"$HERE/run_followup.sh" 3dpw "$DATA/3DPW" "$RES/3dpw"
"${PY[@]}" "$HERE/../src/tools/evaluate.py" --gt "$DATA/3DPW/mot/3DPW-test" --trackers "$RES/3dpw" \
    --names "${F[@]}" "${B[@]}" --filter-unannotated --gap 30 --csv "$RES/3dpw_followup.csv"
