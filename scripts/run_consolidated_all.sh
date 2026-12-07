#!/bin/bash
# Consolidated benchmark: run_consolidated.sh on DanceTrack val and 3DPW test, then evaluate every
# c_* variant against the BoxMOT baselines (same detections) into RESULTS/<ds>_consolidated.csv.
#   scripts/run_consolidated_all.sh DATA RESULTS VENV
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA=$1; RES=$2; VENV=$3
PY=(env -u LD_LIBRARY_PATH "$VENV/bin/python" -I)
C=(c_gpu c_iou c_gpu_crm c_gpu_crm_mo c_cpu_crm c_cpu_crm_gain c_cpu_crm_ge c_cpu_crm_ge_mo c_tex_crm c_gpu_crm_face)
B=(bytetrack ocsort botsort botsort_long strongsort deepocsort)
"$HERE/run_consolidated.sh" dancetrack "$DATA/DanceTrack/val" "$RES/dancetrack"
"${PY[@]}" "$HERE/../src/tools/evaluate.py" --gt "$DATA/DanceTrack/val" --trackers "$RES/dancetrack" \
    --names "${C[@]}" "${B[@]}" --gap 20 --csv "$RES/dancetrack_consolidated.csv"
"$HERE/run_consolidated.sh" 3dpw "$DATA/3DPW" "$RES/3dpw"
"${PY[@]}" "$HERE/../src/tools/evaluate.py" --gt "$DATA/3DPW/mot/3DPW-test" --trackers "$RES/3dpw" \
    --names "${C[@]}" "${B[@]}" --filter-unannotated --gap 30 --csv "$RES/3dpw_consolidated.csv"
