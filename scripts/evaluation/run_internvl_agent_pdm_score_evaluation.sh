#!/usr/bin/env bash
# PDM-score eval of a standalone VLA (InternVL) that emits the trajectory as text.
# This is the Stage 1 eval path -- no AR proposals, no DiT, no learned scorer.
#
# Driven entirely by env vars.
#
# EPDMS=true swaps in the v2 scoring parameters and their PDMScorerV2;
# HUMAN_PENALTY_FILTER picks between EPDMS (true, the
# leaderboard number) and EPDMS* (false, what a paper usually reports as its own).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

log() { echo "[eval $(date '+%Y-%m-%d %H:%M:%S')] $*"; }

hydra_escape_value() {
  printf '%s' "$1" | sed 's/=/\\=/g'
}

PYTHON_BIN="${PYTHON_BIN:-python}"

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${ROOT_DIR}}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${ROOT_DIR}/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${ROOT_DIR}/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}"
export NAVSIM_METRIC_CACHE_ROOT="${NAVSIM_METRIC_CACHE_ROOT:-${NAVSIM_EXP_ROOT}}"

export TORCH_NCCL_ENABLE_MONITORING=0
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH:-}"

: "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH=/path/to/vlm_model_dir}"

AGENT="${AGENT:-internvl_agent}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-eval_${AGENT}}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-${NAVSIM_METRIC_CACHE_ROOT}/metric_cache}"
PROMPT_TYPE="${PROMPT_TYPE:-base}"
CAM_TYPE="${CAM_TYPE:-single}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
EPDMS="${EPDMS:-false}"
HUMAN_PENALTY_FILTER="${HUMAN_PENALTY_FILTER:-true}"
# The v2 entrypoint is the same script under a different hydra config, so the inference -- and
# therefore the trajectory every number is computed from -- is byte-for-byte the v1 one.
if [[ "${EPDMS}" == true ]]; then
  CONFIG_NAME="${CONFIG_NAME:-default_run_epdms_score_gpu}"
else
  CONFIG_NAME="${CONFIG_NAME:-default_run_pdm_score}"
fi
EXPERIMENT_UID="${EXPERIMENT_UID:-$(date +%Y.%m.%d.%H.%M.%S)}"
# Optional override for the result directory instead of a timestamped one under the default path.
OUTPUT_DIR="${OUTPUT_DIR:-}"

cmd=(
  "${PYTHON_BIN}"
  -m
  torch.distributed.run
  --standalone
  "--nproc_per_node=${GPUS_PER_NODE}"
  "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_internvl.py"
  # Before every override, not between them: hydra collects the overrides as one positional group,
  # so a flag that splits them leaves everything after it "unrecognized arguments".
  "--config-name=${CONFIG_NAME}"
  "train_test_split=${TRAIN_TEST_SPLIT}"
  "agent=${AGENT}"
  "agent.checkpoint_path=$(hydra_escape_value "${CHECKPOINT_PATH}")"
  "agent.prompt_type=${PROMPT_TYPE}"
  "agent.cam_type=${CAM_TYPE}"
  "experiment_name=${EXPERIMENT_NAME}"
  "experiment_uid=${EXPERIMENT_UID}"
  "metric_cache_path=${METRIC_CACHE_PATH}"
)

if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  # shellcheck disable=SC2206
  extra_overrides=( ${EVAL_EXTRA_OVERRIDES} )
  cmd+=( "${extra_overrides[@]}" )
fi

if [[ -n "${OUTPUT_DIR}" ]]; then
  mkdir -p "${OUTPUT_DIR}"
  cmd+=( "output_dir=${OUTPUT_DIR}" )
fi

if [[ "${EPDMS}" == true ]]; then
  # `+epdms=true` because neither v1 config defines the key and hydra is in struct mode; it selects
  # the v2 scoring path inside run_pdm_score_internvl.py, which is why it must travel with the v2
  # config name (already in cmd above) rather than on its own.
  cmd+=(
    "+epdms=true"
    "scorer.config.human_penalty_filter=${HUMAN_PENALTY_FILTER}"
  )
fi

log "agent=${AGENT} | split=${TRAIN_TEST_SPLIT} | gpus=${GPUS_PER_NODE} | config=${CONFIG_NAME}"
log "checkpoint=${CHECKPOINT_PATH}"
log "metric_cache_path=${METRIC_CACHE_PATH}"
log "openscene=${OPENSCENE_DATA_ROOT}"
log "maps=${NUPLAN_MAPS_ROOT}"
log "output=${OUTPUT_DIR:-${NAVSIM_EXP_ROOT}/retrandrive/${EXPERIMENT_NAME}/${EXPERIMENT_UID}}"
log "Executing:"
printf '%q ' "${cmd[@]}"
printf '\n'
"${cmd[@]}"
