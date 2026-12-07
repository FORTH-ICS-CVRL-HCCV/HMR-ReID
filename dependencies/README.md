# dependencies/

Filled by `../initialize.sh`; nothing here except this file is tracked.

- `SAM3DBody-cpp/` — the C++/CUDA runtime ([AmmarkoV/SAM3DBody-cpp](https://github.com/AmmarkoV/SAM3DBody-cpp)),
  pinned to the commit used for the paper, with its models in `onnx/` and binaries in `build/`
- `venv_eval/` — Python environment with TrackEval, for `src/tools/evaluate.py` and the other evaluation tools
- `venv_boxmot/` — Python environment with BoxMOT, for the baseline trackers (`src/tools/baselines.py`)
  and the visualisation tools
