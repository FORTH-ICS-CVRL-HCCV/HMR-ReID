#!/bin/bash
# Motion gating experiments of the paper on its five clips:
#   1. computation and deviation: an ungated reference, the box cue and the silhouette cue at
#      sensitivities S, without tracking; src/tools/focus_eval.py compares each gated run
#      with the reference (retained share, ms/frame, speed-up, MPJPE, camera-space error, 2D px);
#   2. tracking accuracy under gating: ungated and silhouette-gated runs with tracking on (the box
#      cue cannot be combined with tracking: --skin-color switches --focus to the silhouette cue),
#      all configurations of scripts/variants.sh, evaluated on the clip windows.
#
#   scripts/run_gating.sh PANOPTIC_DIR DANCETRACK_VAL_DIR PANOPTIC_GT_DIR OUT
# PANOPTIC_DIR holds <session>_hd_00_00.mp4; PANOPTIC_GT_DIR is prepare_panoptic.py's Panoptic-00_00.
# SENS (default "1.5 3 6 12").  Finished runs are skipped.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${FSB_REPO:-$HERE/../dependencies/SAM3DBody-cpp}"
EVAL="$HERE/../src/tools"
PY="${PY:-$HERE/../dependencies/venv_eval/bin/python}"
PAN=$1; DT=$2; PGT=$3; OUT=$4
SENS=${SENS:-"1.5 3 6 12"}
source "$HERE/variants.sh"
# name|source|start|frames|gt dir|gt seq   (Panoptic: 600 frames from 2 min; DanceTrack: from the start)
CLIPS=(
  "pan_haggling1|$PAN/160226_haggling1_hd_00_00.mp4|3600|600|$PGT|160226_haggling1"
  "pan_haggling_b1|$PAN/170221_haggling_b1_hd_00_00.mp4|3600|600|$PGT|170221_haggling_b1"
  "pan_ultimatum1|$PAN/160422_ultimatum1_hd_00_00.mp4|3600|600|$PGT|160422_ultimatum1"
  "dt_0004|$DT/dancetrack0004/img1/%08d.jpg|0|600|$DT|dancetrack0004"
  "dt_0043|$DT/dancetrack0043/img1/%08d.jpg|0|183|$DT|dancetrack0043"
)
run() {   # run DIR NAME CLIP SOURCE START FRAMES [ENV=V ...] -- flags...
    local d=$1 r=$2 clip=$3 src=$4 start=$5 frames=$6; shift 6; local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    [ -s "$d/$r.done" ] && return
    local t0=$(date +%s)
    if env "${envs[@]}" "$REPO/scripts/video.sh" --from "$src" --headless --start $start --frames $frames "$@" \
            > "$d/$r.log" 2>&1; then
        touch "$d/$r.done"; echo "[gating] $clip/$r: $(( $(date +%s) - t0 )) s"
    else
        echo "[gating] $clip/$r: FAILED (see $d/$r.log)"
    fi
}
for c in "${CLIPS[@]}"; do
    IFS='|' read -r clip src start frames gtdir seq <<< "$c"
    # 1. computation and deviation
    D="$OUT/cost/$clip"; mkdir -p "$D"
    run "$D" full $clip "$src" $start $frames -- --skin-color --pose-out "$D/full.pose"
    for s in $SENS; do
        run "$D" box_$s $clip "$src" $start $frames -- --focus $s --pose-out "$D/box_$s.pose"
        run "$D" sil_$s $clip "$src" $start $frames FSB_FOCUS_SKIP_HOLD=1 -- --skin-color --focus $s --pose-out "$D/sil_$s.pose"
    done
    args=(); for s in $SENS; do for cue in box sil; do
        [ -s "$D/${cue}_$s.pose" ] && args+=(--run ${cue}_$s "$D/${cue}_$s.pose" "$D/${cue}_$s.log")
    done; done
    "$PY" "$EVAL/focus_eval.py" --ref "$D/full.pose" --ref-log "$D/full.log" "${args[@]}" --csv "$OUT/cost/$clip.csv"
    # 2. tracking under gating, ground truth clipped to the clip window
    G="$OUT/track/gt/$clip"; mkdir -p "$G/gt"
    awk -F, -v lo=$((start + 1)) -v hi=$((start + frames)) '$1>=lo && $1<=hi' "$gtdir/$seq/gt/gt.txt" > "$G/gt/gt.txt"
    sed "s/^name=.*/name=$clip/" "$gtdir/$seq/seqinfo.ini" > "$G/seqinfo.ini"
    for r in ungated $(for s in $SENS; do [ "$s" != 1.5 ] && echo sil_$s; done); do
        T="$OUT/track/$r"; mkdir -p "$T/logs"; for n in "${NAMES[@]}"; do mkdir -p "$T/$n"; done
        sh=(); for k in "${!NAMES[@]}"; do sh+=(--track-shadow "${SPECS[$k]}" "$T/${NAMES[$k]}/$clip.txt"); done
        focus=(); envs=()
        [ $r != ungated ] && focus=(--focus ${r#sil_}) && envs=(FSB_FOCUS_SKIP_HOLD=1)
        run "$T/logs" $clip $clip "$src" $start $frames "${envs[@]}" -- --skin-match gpu_tex "${sh[@]}" "${focus[@]}"
    done
done
for r in $(ls "$OUT/track" | grep -v '^gt$'); do
    for grp in pan dt; do
        gap=30; [ $grp = dt ] && gap=20
        "$PY" "$EVAL/evaluate.py" --gt "$OUT/track/gt" --trackers "$OUT/track/$r" --names "${NAMES[@]}" \
            --seqs $(ls "$OUT/track/gt" | grep "^$grp") --gap $gap --csv "$OUT/track/${grp}_$r.csv"
    done
done
