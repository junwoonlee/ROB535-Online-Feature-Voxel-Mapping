#!/usr/bin/env bash
# Online feature voxel mapping on one Replica scene (report setting).
#
#   REPLICA_ROOT=/path/to/Replica SCENE=room0 bash run_replica.bash
#   FEATURE_BACKEND=rayfront_naradio bash run_replica.bash   # RADIO features
#
# Any extra arguments are forwarded to run_mapping.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHON_BIN="${PYTHON_BIN:-python}"

REPLICA_ROOT="${REPLICA_ROOT:-data/Replica}"
SCENE="${SCENE:-room0}"
DATASET_ROOT="${DATASET_ROOT:-${REPLICA_ROOT}/${SCENE}}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/replica/${SCENE}}"

FEATURE_BACKEND="${FEATURE_BACKEND:-langslam}"   # langslam = CLIP + MobileSAMV2
LATENT_DIM="${LATENT_DIM:-64}"
DICTIONARY_SIZE="${DICTIONARY_SIZE:-2048}"
if [[ "${FEATURE_BACKEND}" == "rayfront_naradio" ]]; then
  TOPK="${TOPK:-320}"                             # RADIO
else
  TOPK="${TOPK:-16}"                              # CLIP
fi
VOXEL_SIZE="${VOXEL_SIZE:-0.05}"
FRAME_STRIDE="${FRAME_STRIDE:-10}"
POINT_STRIDE="${POINT_STRIDE:-4}"
TRAIN_STEPS="${TRAIN_STEPS:-15}"
REPLAY_SAMPLES="${REPLAY_SAMPLES:-8192}"
TEMPERATURE="${TEMPERATURE:-0.1}"

SEMANTIC_EVAL="${SEMANTIC_EVAL:-1}"
SEMANTIC_GT_SOURCE="${SEMANTIC_GT_SOURCE:-official}"   # official (FindAnything protocol) or vmap
SEMANTIC_GT_ROOT="${SEMANTIC_GT_ROOT:-data/replica-semantic-gt}"
SEMANTIC_VMAP_ROOT="${SEMANTIC_VMAP_ROOT:-data/vmap}"
SEMANTIC_QUERY_PATH="${SEMANTIC_QUERY_PATH:-data/text_queries.zip}"

if [[ ! -d "${DATASET_ROOT}" ]]; then
  echo "Replica scene not found: ${DATASET_ROOT} (set REPLICA_ROOT / SCENE or DATASET_ROOT)" >&2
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
    --semantic-gt-source "${SEMANTIC_GT_SOURCE}"
    --semantic-official-gt-root "${SEMANTIC_GT_ROOT}"
    --semantic-vmap-root "${SEMANTIC_VMAP_ROOT}"
    --semantic-query-path "${SEMANTIC_QUERY_PATH}"
  )
fi

cmd+=("$@")
echo "${cmd[*]}"
"${cmd[@]}"
