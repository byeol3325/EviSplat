#!/bin/bash
# Full EviSplat pipeline for one LERF-OVS scene: pre-processing -> evidence-field training -> inference -> evaluation.
# usage: bash scripts/run_scene.sh <scene> <scene_dir> <label_root> <output_root> [seeds...]
#   scene_dir   : COLMAP scene folder with images/ and sparse/0
#   label_root  : folder with <scene>/frame_*.json (evaluation only)
#   output_root : results go to <output_root>/<scene>
#   seeds       : evidence-field seeds (default: 260907 260908 260909)
# Finished stages leave <output_root>/<scene>/.done_<stage> and are skipped when the script is re-run.
# Environment: run from the repository root; SAM_CKPT points to sam_vit_h_4b8939.pth; PYTHON (default: python).
set -euo pipefail
if [ $# -lt 4 ]; then
  echo "usage: bash scripts/run_scene.sh <scene> <scene_dir> <label_root> <output_root> [seeds...]" >&2
  exit 1
fi
SCENE=$1
DATA=$(realpath -m "$2")
LABELS=$(realpath -m "$3")
ROOT=$(realpath -m "$4")
shift 4
if [ $# -gt 0 ]; then SEEDS=("$@"); else SEEDS=(260907 260908 260909); fi
PY=${PYTHON:-python}
SAM_CKPT=${SAM_CKPT:-ckpts/sam_vit_h_4b8939.pth}
POINT=0.7   # Gaussian threshold of the read-out

O="$ROOT/$SCENE"; LAGA="$O/laga"; FEAT="$O/language_features"; LOG="$O/logs"
mkdir -p "$O/field" "$O/scores" "$O/eval" "$LOG"

stage() {   # stage <name> <command...>
  local name=$1; shift
  if [ -f "$O/.done_$name" ]; then echo "[skip] $SCENE $name"; return; fi
  echo "[run ] $SCENE $name $(date +%F_%T)"; local t0; t0=$(date +%s)
  "$@" > "$LOG/$name.log" 2>&1
  echo "{\"stage\": \"$name\", \"seconds\": $(( $(date +%s) - t0 ))}" > "$O/.done_$name"
  echo "[done] $SCENE $name $(( $(date +%s) - t0 ))s"
}

# 1. SAM masks + CLIP features per view
stage features "$PY" -m evisplat.preprocess.extract_features --dataset_path "$DATA" --output_dir "$FEAT" --sam_ckpt "$SAM_CKPT" --skip_existing
# 2. RGB 3D Gaussian Splatting (30k iterations)
stage gs3d "$PY" -m evisplat.preprocess.train_3dgs -s "$DATA" -m "$LAGA" --language_features "$FEAT" --quiet
# 3. LaGa contrastive affinity features (30k iterations, seed 1)
stage affinity "$PY" -m evisplat.preprocess.train_affinity -m "$LAGA" --iterations 30000 --seed 1 --quiet
# 4. LaGa multi-level clusters, segmentation scores and descriptors
stage descriptors "$PY" -m evisplat.preprocess.build_descriptors --model_path "$LAGA"
# 5. canonical queries (all annotated categories)
stage queries "$PY" -m evisplat.preprocess.make_queries --label_dir "$LABELS/$SCENE" --out "$O/queries.json"
# 6. view-mask association cache and observation bank
stage cache "$PY" -m evisplat.preprocess.build_association_cache --scene "$SCENE" --source_path "$DATA" --mask_dir "$FEAT" --model_dir "$LAGA" --out "$O/association_cache.pt"
stage bank "$PY" -m evisplat.preprocess.build_observation_bank --scene "$SCENE" --source_path "$DATA" --mask_dir "$FEAT" --model_dir "$LAGA" --out "$O/observation_bank.pth"
# 7-9. evidence field, query-time scores and evaluation per seed
for s in "${SEEDS[@]}"; do
  stage "field_$s" "$PY" -m evisplat.training.train_field --scene "$SCENE" --source_path "$DATA" --mask_dir "$FEAT" --cache "$O/association_cache.pt" --seed "$s" --out "$O/field/seed$s.pth"
  stage "export_$s" "$PY" -m evisplat.inference.export_scores --model_dir "$LAGA" --field "$O/field/seed$s.pth" --cache "$O/association_cache.pt" \
    --bank "$O/observation_bank.pth" --queries "$O/queries.json" --scene "$SCENE" --out "$O/scores/seed$s.pth"
  stage "eval_$s" "$PY" -m evisplat.inference.evaluate --model_dir "$LAGA" --scores "$O/scores/seed$s.pth" --label_root "$LABELS" --scene "$SCENE" \
    --queries "$O/queries.json" --point_thresh "$POINT" --out "$O/eval/seed$s.json"
done
echo "[all ] $SCENE done"
