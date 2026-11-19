#!/bin/bash
# EviSplat on the four LERF-OVS scenes, followed by the summary over scenes and seeds.
# usage: bash scripts/run_lerf_ovs.sh <data_root> <output_root> [gpu_list]
#   data_root   : folder with <scene>/ (images/, sparse/0) and label/<scene>/frame_*.json
#   output_root : results go to <output_root>/<scene>; the summary to <output_root>/summary.json
#   gpu_list    : optional comma-separated GPU ids (e.g. 0,1,2,3); scenes are spread over the GPUs and each GPU runs
#                 its scenes one after another. Without it the scenes run sequentially on the visible GPU.
# Environment: run from the repository root; SAM_CKPT, PYTHON as for run_scene.sh; SEEDS (default: 260907 260908 260909).
set -euo pipefail
if [ $# -lt 2 ]; then
  echo "usage: bash scripts/run_lerf_ovs.sh <data_root> <output_root> [gpu_list]" >&2
  exit 1
fi
DATA_ROOT=$(realpath -m "$1")
OUT_ROOT=$(realpath -m "$2")
GPU_LIST=${3:-}
SCENES=(figurines teatime ramen waldo_kitchen)
read -r -a SEEDS <<< "${SEEDS:-260907 260908 260909}"
PY=${PYTHON:-python}
HERE=$(dirname "$(realpath "$0")")
mkdir -p "$OUT_ROOT"

run_one() {   # run_one <scene>
  bash "$HERE/run_scene.sh" "$1" "$DATA_ROOT/$1" "$DATA_ROOT/label" "$OUT_ROOT" "${SEEDS[@]}"
}

if [ -z "$GPU_LIST" ]; then
  for scene in "${SCENES[@]}"; do run_one "$scene"; done
else
  IFS=',' read -r -a GPUS <<< "$GPU_LIST"
  pids=()
  for lane in "${!GPUS[@]}"; do
    (
      export CUDA_VISIBLE_DEVICES=${GPUS[$lane]}
      for i in "${!SCENES[@]}"; do
        if [ $(( i % ${#GPUS[@]} )) -eq "$lane" ]; then run_one "${SCENES[$i]}"; fi
      done
    ) &
    pids+=($!)
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if [ "$status" -ne 0 ]; then echo "at least one scene failed; see <output_root>/<scene>/logs" >&2; exit 1; fi
fi

"$PY" -m evisplat.inference.aggregate --root "$OUT_ROOT" --out "$OUT_ROOT/summary.json"
