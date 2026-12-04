#!/usr/bin/env bash
# Online feature voxel mapping on one SemanticKITTI sequence with LiDAR depth (report setting).
#
#   KITTI_ROOT=/path/to/kitti SEQUENCE=00 bash run_kitti.bash
#   FEATURE_BACKEND=rayfront_naradio bash run_kitti.bash   # RADIO features
#
# KITTI_ROOT must contain sequences/<SEQUENCE>/{calib.txt,times.txt,image_2,velodyne,labels} and poses/<SEQUENCE>.txt.
# Any extra arguments are forwarded to run_mapping.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHON_BIN="${PYTHON_BIN:-python}"

KITTI_ROOT="${KITTI_ROOT:-data/kitti}"
SEQUENCE="${SEQUENCE:-00}"
DATASET_ROOT="${DATASET_ROOT:-${KITTI_ROOT}/sequences/${SEQUENCE}}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/kitti/${SEQUENCE}}"

FEATURE_BACKEND="${FEATURE_BACKEND:-langslam}"   # langslam = CLIP + MobileSAMV2
LATENT_DIM="${LATENT_DIM:-64}"
DICTIONARY_SIZE="${DICTIONARY_SIZE:-2048}"
if [[ "${FEATURE_BACKEND}" == "rayfront_naradio" ]]; then
  TOPK="${TOPK:-320}"                             # RADIO
else
  TOPK="${TOPK:-16}"                              # CLIP
fi
VOXEL_SIZE="${VOXEL_SIZE:-0.30}"
FRAME_STRIDE="${FRAME_STRIDE:-10}"
POINT_STRIDE="${POINT_STRIDE:-1}"
TRAIN_STEPS="${TRAIN_STEPS:-15}"
REPLAY_SAMPLES="${REPLAY_SAMPLES:-12288}"
TEMPERATURE="${TEMPERATURE:-0.1}"
MAX_ASSOCIATION_DISTANCE="${MAX_ASSOCIATION_DISTANCE:-1.0}"
SEMANTIC_EVAL="${SEMANTIC_EVAL:-1}"

if [[ ! -d "${DATASET_ROOT}" ]]; then
  echo "KITTI sequence not found: ${DATASET_ROOT} (set KITTI_ROOT / SEQUENCE or DATASET_ROOT)" >&2
  exit 1
fi

cmd=(
  "${PYTHON_BIN}" run_mapping.py
  --dataset-root "${DATASET_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --feature-backend "${FEATURE_BACKEND}"
  --backend fvdb
  --latent-dim "${LATENT_DIM}"
  --dictionary-size "${DICTIONARY_SIZE}"
  --decoder-sparse-topk "${TOPK}"
  --temperature "${TEMPERATURE}"
  --voxel-size "${VOXEL_SIZE}"
  --frame-stride "${FRAME_STRIDE}"
  --point-stride "${POINT_STRIDE}"
  --train-steps-per-frame "${TRAIN_STEPS}"
  --replay-samples-per-frame "${REPLAY_SAMPLES}"
)

if [[ "${SEMANTIC_EVAL}" == "1" ]]; then
  cmd+=(
    --semantic-eval
    --semantic-max-association-distance "${MAX_ASSOCIATION_DISTANCE}"
  )
fi

cmd+=("$@")
echo "${cmd[*]}"
"${cmd[@]}"
