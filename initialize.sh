#!/bin/bash
# Fetch and build everything HMR-ReID needs, into dependencies/:
#   dependencies/SAM3DBody-cpp   the C++/CUDA runtime (HMR, person slots, render-and-compare,
#                                motion gating), pinned to the commit used for the paper, built
#                                with its own scripts/setup.sh (system packages, models, build)
#   dependencies/venv_eval       TrackEval (HOTA/IDF1) and the evaluation scripts' packages
#   dependencies/venv_boxmot     BoxMOT, for the baseline trackers
#
#   ./initialize.sh [--latest] [--skip-runtime] [--skip-venvs] [-- setup.sh flags...]
#     --latest        use SAM3DBody-cpp's current main instead of the pinned commit
#     --skip-runtime  do not clone/build SAM3DBody-cpp
#     --skip-venvs    do not create the Python environments
#   Anything after "--" goes to SAM3DBody-cpp/scripts/setup.sh, e.g. -- --cuda-arch 86 -j 8
set -e
THISDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEP="$THISDIR/dependencies"
RUNTIME_URL="https://github.com/AmmarkoV/SAM3DBody-cpp.git"
RUNTIME_COMMIT="873367622bc37da3ad57371758401c9ce1010287"
TRACKEVAL_URL="git+https://github.com/JonathonLuiten/TrackEval.git@12c8791b303e0a0b50f753af204249e622d0281a"

LATEST=0; SKIP_RUNTIME=0; SKIP_VENVS=0; SETUP_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --latest)       LATEST=1; shift ;;
        --skip-runtime) SKIP_RUNTIME=1; shift ;;
        --skip-venvs)   SKIP_VENVS=1; shift ;;
        --)             shift; SETUP_ARGS=("$@"); break ;;
        -h|--help)      sed -n 2,16p "$0"; exit 0 ;;
        *)              echo "unknown option $1 (see --help)"; exit 1 ;;
    esac
done
mkdir -p "$DEP"

if [ $SKIP_RUNTIME -eq 0 ]; then
    if [ ! -d "$DEP/SAM3DBody-cpp/.git" ]; then
        echo "=== Cloning SAM3DBody-cpp ==="
        git clone "$RUNTIME_URL" "$DEP/SAM3DBody-cpp"
    fi
    cd "$DEP/SAM3DBody-cpp"
    git fetch --quiet origin
    if [ $LATEST -eq 1 ]; then git checkout --quiet origin/main; else git checkout --quiet "$RUNTIME_COMMIT"; fi
    echo "=== SAM3DBody-cpp at $(git rev-parse --short HEAD) ==="
    bash scripts/setup.sh "${SETUP_ARGS[@]}"
    cd "$THISDIR"
fi

if [ $SKIP_VENVS -eq 0 ]; then
    if [ ! -x "$DEP/venv_eval/bin/python" ]; then
        echo "=== Creating dependencies/venv_eval (TrackEval) ==="
        python3 -m venv "$DEP/venv_eval"
        "$DEP/venv_eval/bin/pip" install --upgrade pip
        "$DEP/venv_eval/bin/pip" install "numpy<2" scipy "$TRACKEVAL_URL"
    fi
    if [ ! -x "$DEP/venv_boxmot/bin/python" ]; then
        echo "=== Creating dependencies/venv_boxmot (BoxMOT baselines, visualisation) ==="
        python3 -m venv "$DEP/venv_boxmot"
        "$DEP/venv_boxmot/bin/pip" install --upgrade pip
        "$DEP/venv_boxmot/bin/pip" install boxmot==25.0.0 opencv-python pillow matplotlib
    fi
fi

echo
echo "Done.  Runtime binary: dependencies/SAM3DBody-cpp/build/fast_sam_3dbody_render"
echo "See README.md for preparing the datasets and reproducing the experiments."
