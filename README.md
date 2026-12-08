# HMR-ReID

Code for the VISAPP 2027 paper **Persistent Human Tracking via Human Mesh Recovery, Training-Free
Identity Association, and Efficient Motion-Gated Inference** (Ammar Qammaz and Antonis Argyros,
Institute of Computer Science, FORTH).

![Qualitative results: detections with identities, recovered meshes overlaid on the frame, and the accumulated avatars](doc/reid.jpg)

*DanceTrack, 3DPW and CMU Panoptic. Left to right: person detections with their identities, the recovered
coloured meshes over the frame, and each person's avatar as accumulated over the video (semi-transparent
parts have not been observed yet).*

Human mesh recovery models such as SAM 3D Body regress every detected person in isolation, so
detection order is not identity. This work keeps identities by comparing appearance on the
recovered body surface itself:

- **Per-vertex appearance model.** Each person's regressed mesh is projected into every frame; the
  visible vertices sample the image, weighted by viewing angle, into a running colour per vertex
  (and a UV texture), which also yields a full-colour avatar of each person.
- **Co-visibility discrepancy.** The mean colour difference between a detection and a stored
  person over the vertices both have observed, for all detection/person pairs in one GPU
  render-and-compare pass.
- **Persistent person slots.** Detections are assigned to slots by box overlap, appearance and 3D
  position; slots are never discarded, so people who leave and come back are re-identified.
- **Silhouette motion gating.** The same per-vertex samples tell whether a person has moved since
  their last regression; people who did not move keep their previous solution and the HMR backbone
  runs only for the others.

Nothing is trained: no re-identification network and no dataset-specific tuning.

The runtime (detector, HMR, rendering, slots, gating) is
[SAM3DBody-cpp](https://github.com/AmmarkoV/SAM3DBody-cpp), a C++/CUDA implementation of
SAM 3D Body. This repository adds the experiment drivers and the evaluation used in the paper.

## Layout

```
initialize.sh        fetches and builds everything into dependencies/
src/tools/           evaluation, baseline trackers, data preparation and visualisation (Python)
scripts/             experiment drivers (bash)
  variants.sh          the paper's named configurations (Ours-IoU, Ours-GPU, F1, Ours-full, Ours-open)
  run_paper.sh         tracking benchmarks: 3DPW, DanceTrack, CMU Panoptic, PersonPath22
  run_gating.sh        motion gating: computation, pose deviation, tracking accuracy under gating
  demo.sh              one video or the webcam: live view, tracks as CSV, annotated video
  make_viz.sh          qualitative videos (boxes, textured meshes, avatars)
  run_*.sh             the intermediate experiments (association variants, ablations, gating sweeps)
  personpath22_subset.txt   the 29 PersonPath22 test videos used (median GT box height >= 200 px)
dependencies/        created by initialize.sh: SAM3DBody-cpp and the Python environments
```

## Installation

Linux with an NVIDIA GPU (CUDA 12.x, cuDNN 9.x), CMake and Python 3.

```
git clone https://github.com/FORTH-ICS-CVRL-HCCV/HMR-ReID
cd HMR-ReID
./initialize.sh
```

`initialize.sh` clones SAM3DBody-cpp into `dependencies/SAM3DBody-cpp` at the commit used for the
paper and runs its `scripts/setup.sh`, which installs the system packages, downloads the models
from HuggingFace (about 5 GB) and builds the binaries. It then creates two Python environments:
`dependencies/venv_eval` (TrackEval) and `dependencies/venv_boxmot` (BoxMOT baselines,
visualisation).

- `./initialize.sh --latest` uses SAM3DBody-cpp's current `main` instead of the pinned commit.
- Flags after `--` go to SAM3DBody-cpp's `setup.sh`, e.g. `./initialize.sh -- --cuda-arch 86 -j 8`.
- `--skip-runtime` / `--skip-venvs` skip either part.

The renderer needs an OpenGL context. On a headless machine run it under VirtualGL with an EGL
device (e.g. `vglrun -d egl0`) and an X server such as Xvfb.

## Quick start

Track the people in a video, watch it live and get the tracks as CSV:

```
scripts/demo.sh my_video.mp4                     # a video file
scripts/demo.sh "frames/%06d.jpg"                # an image sequence
scripts/demo.sh 0                                # the webcam
```

Two windows open: the video with every person's mesh drawn in the colours accumulated for them,
and the avatars of the people in view as they build up. Close the window to stop. The results go to
`results/demo/<name>/`:

| File | Content |
|---|---|
| `tracks_ours_full.csv` | the paper's full configuration (Ours-full) |
| `tracks_ours_open.csv` | Ours-open, for scenes where new people keep arriving |
| `tracks_ours_iou.csv`, `tracks_ours_gpu.csv`, `tracks_f1.csv` | the other configurations, from the same pass |
| `poses.bin` | each person's 3D skeleton per frame |
| `run.log` | the renderer's log |

Each CSV row is one person in one frame, in MOTChallenge format (1-based frame and identity, box in
pixels, detector score):

```
frame,id,x,y,w,h,score,-1,-1,-1
1,1,1669.32,431.63,116.94,378.88,0.8954,-1,-1,-1
1,2,989.04,375.62,83.72,293.62,0.8947,-1,-1,-1
```

Options, as environment variables:

```
VIZ=1 scripts/demo.sh my_video.mp4               # also render results/demo/my_video/my_video.mp4:
                                                 # identity boxes, textured meshes and avatars
HEADLESS=1 scripts/demo.sh my_video.mp4          # no windows (on a server, run under an OpenGL
                                                 # context, e.g. vglrun -d egl0 with Xvfb)
START=300 FRAMES=600 scripts/demo.sh my_video.mp4    # only frames 300-899
```

With ground truth in MOTChallenge layout (`GT/<sequence>/gt/gt.txt` and `seqinfo.ini`), score the
tracks and write the metrics to a CSV (one row per configuration):

```
mkdir -p results/eval/my_video
for c in ours_full ours_open; do
  mkdir -p results/eval/my_video/$c
  cp results/demo/my_video/tracks_$c.csv results/eval/my_video/$c/my_video.txt
done
dependencies/venv_eval/bin/python src/tools/evaluate.py --gt GT --seqs my_video \
    --trackers results/eval/my_video --names ours_full ours_open --gap 30 --csv results/eval/my_video.csv
```

## Datasets

The datasets are not redistributed; obtain them from their providers.

| Dataset | Used for | Preparation |
|---|---|---|
| [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) test split | tracking (actors only) | `src/tools/prepare_3dpw.py DATA DATA/mot` builds boxes from confident 2D keypoints; predictions that overlap no ground-truth box (unannotated bystanders) are ignored for every method |
| [DanceTrack](https://github.com/DanceTrack/DanceTrack) val | tracking, gating | as distributed (MOTChallenge layout) |
| [CMU Panoptic](http://domedb.perception.cs.cmu.edu/) `160226_haggling1`, `170221_haggling_b1`, `160422_ultimatum1`, HD camera `00_00` | open-set tracking, gating | `src/tools/prepare_panoptic.py` projects the 3D skeletons into the camera (with lens distortion) and drops boxes hidden by nearer people |
| [PersonPath22](https://amazon-science.github.io/tracking-dataset/personpath22.html) test | tracking | the videos in `scripts/personpath22_subset.txt`; ground truth in MOTChallenge layout, scored with `--person-path-22` |

## Reproducing the experiments

Tracking (every configuration from one inference pass per sequence, then HOTA, IDF1 and the
re-identification metrics):

```
scripts/run_paper.sh 3dpw         DATA/3DPW         results/3dpw
scripts/run_paper.sh dancetrack   DATA/DanceTrack   results/dancetrack
scripts/run_paper.sh panoptic     DATA/Panoptic     results/panoptic
scripts/run_paper.sh personpath22 DATA/PersonPath22 results/personpath22
```

Baseline trackers (ByteTrack, OC-SORT, BoT-SORT, BoT-SORT with unlimited track memory,
StrongSORT, Deep OC-SORT) run on exactly the same detections, read from our output:

```
dependencies/venv_boxmot/bin/python src/tools/baselines.py --dets results/3dpw/ours_iou \
    --gt DATA/3DPW/mot/3DPW-test --img "DATA/3DPW/imageFiles/{seq}/image_{f0:05d}.jpg" --out results/3dpw
```

Motion gating:

```
scripts/run_gating.sh DATA/Panoptic DATA/DanceTrack/val DATA/Panoptic/mot/Panoptic-00_00 results/gating
```

Outputs are MOTChallenge files (`results/<dataset>/<configuration>/<sequence>.txt`) and CSV
summaries. `src/tools/evaluate.py` reports HOTA, AssA, DetA, IDF1, MOTA, ID switches, ReID@gap
(re-identification after an absence of at least the gap) and FalseReID (newcomers given an identity
already used by someone else); `src/tools/id_diagnostics.py` breaks re-entries down into
recovered, new identity and swap.

### Configurations

All configurations are defined in `scripts/variants.sh` as association settings of one inference
pass. Ours-IoU and Ours-GPU are strictly causal; Ours-full and Ours-open revise labels with at most
30 frames of delay. Ours-open adds dormant-slot abstention and an absence-dependent reclaim
threshold for open sets, where new people keep arriving.

## Visualisation

`scripts/demo.sh` shows the tracking live and, with `VIZ=1`, renders the annotated video.
`scripts/make_viz.sh` renders a video with identity boxes, the textured mesh overlay and
the accumulated avatars; `src/tools/draw_tracks.py` draws boxes only;
`src/tools/skeleton_overlay.py` draws the recovered skeletons in identity colours.

## Citation

```
@inproceedings{qammaz2027hmrreid,
  author    = {Qammaz, Ammar and Argyros, Antonis},
  title     = {Persistent Human Tracking via Human Mesh Recovery, Training-Free Identity Association,
               and Efficient Motion-Gated Inference},
  booktitle = {International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```
