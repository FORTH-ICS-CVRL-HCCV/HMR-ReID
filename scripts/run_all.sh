#!/bin/bash
# Full re-identification benchmark: our person slots (3 association modes, one inference pass),
# BoxMOT baselines on the same detections, then TrackEval + gap re-identification.
#
#   scripts/run_all.sh DATA RESULTS VENV
#
# DATA     : holds 3DPW/ (imageFiles, sequenceFiles, mot/ from prepare_3dpw.py) and DanceTrack/val
# RESULTS  : output root (results/<dataset>/<tracker>/<seq>.txt, results/<dataset>.csv)
# VENV     : python venv with boxmot + trackeval
# Every stage skips finished sequences, so re-running resumes.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA=$1; RES=$2; VENV=$3
PY=(env -u LD_LIBRARY_PATH "$VENV/bin/python" -I)   # system CUDA libs break torch's cuDNN
NAMES=(ours_gpu ours_cpu ours_none bytetrack ocsort botsort botsort_long strongsort deepocsort)

"$HERE/run_ours.sh" dancetrack "$DATA/DanceTrack/val" "$RES/dancetrack"
"${PY[@]}" "$HERE/../src/tools/baselines.py" --dets "$RES/dancetrack/ours_none" --gt "$DATA/DanceTrack/val" \
    --img "$DATA/DanceTrack/val/{seq}/img1/{f1:08d}.jpg" --out "$RES/dancetrack" --weights-dir "$DATA/weights"
"${PY[@]}" "$HERE/../src/tools/evaluate.py" --gt "$DATA/DanceTrack/val" --trackers "$RES/dancetrack" \
    --names "${NAMES[@]}" --gap 20 --csv "$RES/dancetrack.csv"

"$HERE/run_ours.sh" 3dpw "$DATA/3DPW" "$RES/3dpw"
"${PY[@]}" "$HERE/../src/tools/baselines.py" --dets "$RES/3dpw/ours_none" --gt "$DATA/3DPW/mot/3DPW-test" \
    --img "$DATA/3DPW/imageFiles/{seq}/image_{f0:05d}.jpg" --out "$RES/3dpw" --weights-dir "$DATA/weights"
"${PY[@]}" "$HERE/../src/tools/evaluate.py" --gt "$DATA/3DPW/mot/3DPW-test" --trackers "$RES/3dpw" \
    --names "${NAMES[@]}" --filter-unannotated --gap 30 --csv "$RES/3dpw.csv"
