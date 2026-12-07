# Named association configurations of the paper, as --track-shadow specs of
# dependencies/SAM3DBody-cpp/build/fast_sam_3dbody_render (sourced by the run scripts).
# A shadow re-runs only the association on the main pass's detections, meshes and colour
# observations, so every configuration of one sequence comes from a single inference pass.
#
#   Ours-IoU   box overlap only                                     (causal)
#   Ours-GPU   + per-vertex appearance, GPU render-and-compare      (causal)
#   F1         CPU appearance, illumination gain, evidence, 3D cues, retroactive relabelling
#   Ours-full  (F2) UV-texture appearance, confirmed re-entry, 3D proximity and speed limit,
#              retroactive relabelling (labels revised with at most 30 frames of delay)
#   Ours-open  Ours-full + dormant-slot abstention (30 frames) + absence-dependent reclaim
#              threshold a >= 0.35 + 0.1 log2(1 + dt)
OURS_IOU="none"
OURS_GPU="gpu"
F1="cpu,confirm=3,rc=0.35,margin=0.1,gain=0.33,evid=3000,pos3d=0.5,vmax=8,retro=1,motion=0"
OURS_FULL="gpu_tex,confirm=3,rc=0.35,margin=0.1,pos3d=0.5,vmax=8,retro=1,motion=0"
OURS_OPEN="$OURS_FULL,stale=30,rcabs=0.1"
NAMES=(ours_iou ours_gpu f1 ours_full ours_open)
SPECS=("$OURS_IOU" "$OURS_GPU" "$F1" "$OURS_FULL" "$OURS_OPEN")
