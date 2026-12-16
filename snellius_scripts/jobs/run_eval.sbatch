#!/bin/bash
# Generic JaxMARL-HFT validation job. Submit through snellius_scripts/submit_eval.sh.
set -euo pipefail

cd "${REPO_ROOT:-/home/adong/JaxMARL-HFT}"

source snellius_scripts/00_cluster.sh
if [[ -z "${EXP_FILE:-}" ]]; then
  echo "ERROR: EXP_FILE is not set. Use snellius_scripts/submit_eval.sh." >&2
  exit 1
fi
# shellcheck source=/dev/null
source "${EXP_FILE}"

load_snellius_python
source "${VENV_DIR}/bin/activate"

export PYTHONNOUSERSITE=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export MPLBACKEND=Agg

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-true}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}"
export JAX_COMPILATION_CACHE_DIR="${CACHE_ROOT}/jax_compilation_cache"
mkdir -p "${JAX_COMPILATION_CACHE_DIR}"

if [[ ! -f "${ENV_CONFIG}" ]]; then
  echo "ERROR: environment config does not exist: ${ENV_CONFIG}" >&2
  exit 2
fi

CONFIG_DATA_PATH="$(
  python -c 'import json, os; cfg=json.load(open(os.environ["ENV_CONFIG"])); print(cfg["world_config"].get("dataPath", os.environ["DATA_ROOT"]))'
)"
CONFIG_ALPHATRADE_PATH="$(
  python -c 'import json, os; cfg=json.load(open(os.environ["ENV_CONFIG"])); print(cfg["world_config"].get("alphatradePath", os.environ["REPO_ROOT"]))'
)"
CONFIG_TIME_PERIOD="$(
  python -c 'import json, os; cfg=json.load(open(os.environ["ENV_CONFIG"])); print(cfg["world_config"].get("timePeriod", ""))'
)"
if [[ -n "${CONFIG_TIME_PERIOD}" && "${CONFIG_TIME_PERIOD}" != "${PERIOD}" ]]; then
  echo "ERROR: ENV_CONFIG split mismatch: ${ENV_CONFIG} has timePeriod=${CONFIG_TIME_PERIOD}, but PERIOD=${PERIOD}" >&2
  exit 2
fi

LOBSTER_DIR="${CONFIG_DATA_PATH}/rawLOBSTER/${STOCK}/${PERIOD}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${CONFIG_ALPHATRADE_PATH}/checkpoints/MARLCheckpoints}"
if [[ "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_mm_risk_sweep_all_checkpoints.py" || "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_ex_risk_sweep_all_checkpoints.py" || "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_combo_risk_sweep_all_checkpoints.py" || "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_stop_quoting_runs.py" ]]; then
  CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${RESTORE_PROJECT}"
else
  CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${RESTORE_PROJECT}/${RESTORE_RUN}"
fi
RUN_ID="${EXP_NAME}_${SLURM_JOB_ID}"
RUN_DIR="${RUN_ROOT}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

EVAL_EXTRA_OVERRIDES=()
if [[ "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_checkpoint_rho_ex_reference.py" ]]; then
  RHO_EX_OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/results/rho_ex_reference_validation}"
  mkdir -p "${RHO_EX_OUTPUT_DIR}"

  CHECKPOINT_STEP="${RESTORE_STEP:-latest}"
  if [[ -z "${CHECKPOINT_STEP}" || "${CHECKPOINT_STEP}" == "latest" || "${CHECKPOINT_STEP}" == "none" ]]; then
    CHECKPOINT_STEP="-1"
  fi

  EVAL_EXTRA_OVERRIDES=(
    TimePeriod="${PERIOD}"
    CHECKPOINT_DIR="${CHECKPOINT_DIR}"
    CHECKPOINT_STEP="${CHECKPOINT_STEP}"
    OUTPUT_DIR="${RHO_EX_OUTPUT_DIR}"
  )
elif [[ "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_checkpoint_mm_risk_baseline.py" ]]; then
  MM_RISK_OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/results/mm_risk_sweep_baseline}"
  mkdir -p "${MM_RISK_OUTPUT_DIR}"

  CHECKPOINT_STEP="${RESTORE_STEP:-latest}"
  if [[ -z "${CHECKPOINT_STEP}" || "${CHECKPOINT_STEP}" == "latest" || "${CHECKPOINT_STEP}" == "none" ]]; then
    CHECKPOINT_STEP="-1"
  fi

  EVAL_EXTRA_OVERRIDES=(
    TimePeriod="${PERIOD}"
    CHECKPOINT_DIR="${CHECKPOINT_DIR}"
    CHECKPOINT_STEP="${CHECKPOINT_STEP}"
    OUTPUT_DIR="${MM_RISK_OUTPUT_DIR}"
    NUM_STEPS_EVAL="${NUM_STEPS}"
    EVAL_COMBOS="'${EVAL_COMBOS:-BB,LL,BL,LB}'"
    DETERMINISTIC_EVAL="${DETERMINISTIC_EVAL:-False}"
  )
elif [[ "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_mm_risk_sweep_all_checkpoints.py" ]]; then
  if [[ -n "${MM_RISK_ALL_RESULT_DIR_NAME:-}" ]]; then
    MM_RISK_ALL_DEFAULT_RESULT_DIR="${MM_RISK_ALL_RESULT_DIR_NAME}"
  elif [[ "${PERIOD}" == "test" ]]; then
    MM_RISK_ALL_DEFAULT_RESULT_DIR="mm_risk_sweep_all_test"
  else
    MM_RISK_ALL_DEFAULT_RESULT_DIR="mm_risk_sweep_all_validation"
  fi
  MM_RISK_ALL_OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/results/${MM_RISK_ALL_DEFAULT_RESULT_DIR}}"
  mkdir -p "${MM_RISK_ALL_OUTPUT_DIR}"

  EVAL_EXTRA_OVERRIDES=(
    TimePeriod="${PERIOD}"
    CHECKPOINT_ROOT="${CHECKPOINT_ROOT}"
    OUTPUT_DIR="${MM_RISK_ALL_OUTPUT_DIR}"
    NUM_STEPS_EVAL="${NUM_STEPS}"
    EVAL_COMBOS="'${EVAL_COMBOS:-BB,LL,BL,LB}'"
    DETERMINISTIC_EVAL="${DETERMINISTIC_EVAL:-False}"
    BATCH_DRY_RUN="${BATCH_DRY_RUN:-False}"
    AGGREGATE_EPISODE_CSV="${AGGREGATE_EPISODE_CSV:-mm_risk_sweep_all_episode_metrics.csv}"
  )
elif [[ "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_ex_risk_sweep_all_checkpoints.py" ]]; then
  if [[ -n "${EX_RISK_ALL_RESULT_DIR_NAME:-}" ]]; then
    EX_RISK_ALL_DEFAULT_RESULT_DIR="${EX_RISK_ALL_RESULT_DIR_NAME}"
  elif [[ "${PERIOD}" == "test" ]]; then
    EX_RISK_ALL_DEFAULT_RESULT_DIR="exec_risk_sweep_all_test"
  else
    EX_RISK_ALL_DEFAULT_RESULT_DIR="exec_risk_sweep_all_validation"
  fi
  EX_RISK_ALL_OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/results/${EX_RISK_ALL_DEFAULT_RESULT_DIR}}"
  mkdir -p "${EX_RISK_ALL_OUTPUT_DIR}"

  EVAL_EXTRA_OVERRIDES=(
    TimePeriod="${PERIOD}"
    CHECKPOINT_ROOT="${CHECKPOINT_ROOT}"
    OUTPUT_DIR="${EX_RISK_ALL_OUTPUT_DIR}"
    NUM_STEPS_EVAL="${NUM_STEPS}"
    EVAL_COMBOS="'${EVAL_COMBOS:-BB,LL,BL,LB}'"
    DETERMINISTIC_EVAL="${DETERMINISTIC_EVAL:-False}"
    BATCH_DRY_RUN="${BATCH_DRY_RUN:-False}"
    AGGREGATE_EPISODE_CSV="${AGGREGATE_EPISODE_CSV:-exec_risk_sweep_all_episode_metrics.csv}"
    EXPORT_EXEC_TRAJECTORY="${EXPORT_EXEC_TRAJECTORY:-False}"
    EXPORT_EXEC_TRAJECTORY_COMBO="'${EXPORT_EXEC_TRAJECTORY_COMBO:-LL}'"
  )
elif [[ "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_combo_risk_sweep_all_checkpoints.py" ]]; then
  if [[ -n "${COMBO_RISK_ALL_RESULT_DIR_NAME:-}" ]]; then
    COMBO_RISK_ALL_DEFAULT_RESULT_DIR="${COMBO_RISK_ALL_RESULT_DIR_NAME}"
  elif [[ "${PERIOD}" == "test" ]]; then
    COMBO_RISK_ALL_DEFAULT_RESULT_DIR="combo_risk_sweep_all_test"
  else
    COMBO_RISK_ALL_DEFAULT_RESULT_DIR="combo_risk_sweep_all_validation"
  fi
  COMBO_RISK_ALL_OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/results/${COMBO_RISK_ALL_DEFAULT_RESULT_DIR}}"
  mkdir -p "${COMBO_RISK_ALL_OUTPUT_DIR}"

  EVAL_EXTRA_OVERRIDES=(
    TimePeriod="${PERIOD}"
    CHECKPOINT_ROOT="${CHECKPOINT_ROOT}"
    OUTPUT_DIR="${COMBO_RISK_ALL_OUTPUT_DIR}"
    NUM_STEPS_EVAL="${NUM_STEPS}"
    EVAL_COMBOS="'${EVAL_COMBOS:-BB,LL,BL,LB}'"
    DETERMINISTIC_EVAL="${DETERMINISTIC_EVAL:-False}"
    BATCH_DRY_RUN="${BATCH_DRY_RUN:-False}"
    AGGREGATE_EPISODE_CSV="${AGGREGATE_EPISODE_CSV:-combo_risk_sweep_all_episode_metrics.csv}"
    EXPORT_EXEC_TRAJECTORY="${EXPORT_EXEC_TRAJECTORY:-False}"
    EXPORT_EXEC_TRAJECTORY_COMBO="'${EXPORT_EXEC_TRAJECTORY_COMBO:-LL}'"
  )
elif [[ "${EVAL_SCRIPT}" == "gymnax_exchange/jaxrl/MARL/eval_stop_quoting_runs.py" ]]; then
  # Stop-quoting study: every run sq_rho<label>_seed<seed> of the project at the
  # steps in BATCH_STEPS. OUTPUT_DIR may be shared by several jobs: a checkpoint
  # that already has its files there is not evaluated again.
  STOP_QUOTING_OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/results/stop_quoting_eval_${PERIOD}}"
  mkdir -p "${STOP_QUOTING_OUTPUT_DIR}"

  EVAL_EXTRA_OVERRIDES=(
    TimePeriod="${PERIOD}"
    CHECKPOINT_ROOT="${CHECKPOINT_ROOT}"
    OUTPUT_DIR="${STOP_QUOTING_OUTPUT_DIR}"
    NUM_STEPS_EVAL="${NUM_STEPS}"
    EVAL_COMBOS="'${EVAL_COMBOS:-BB,LL}'"
    DETERMINISTIC_EVAL="${DETERMINISTIC_EVAL:-False}"
    BATCH_DRY_RUN="${BATCH_DRY_RUN:-False}"
    BATCH_STEPS="'${BATCH_STEPS:-250,500}'"
    BATCH_RUNS="'${BATCH_RUNS:-}'"
    BATCH_SEEDS="'${BATCH_SEEDS:-}'"
    BATCH_SKIP_EXISTING="${BATCH_SKIP_EXISTING:-True}"
    BATCH_TAG="'${BATCH_TAG:-}'"
  )
fi

# Reproducibility snapshot
cp "${EXP_FILE}" "${RUN_DIR}/experiment.env"
git rev-parse HEAD > "${RUN_DIR}/git_commit.txt" 2>/dev/null || true
python -m pip freeze > "${RUN_DIR}/pip_freeze.txt" || true
{
  echo "RUN_ID=${RUN_ID}"
  echo "JOB_ID=${SLURM_JOB_ID}"
  echo "NODE=$(hostname)"
  echo "STARTED=$(date -Is)"
  echo "REPO_ROOT=${REPO_ROOT}"
  echo "DATA_ROOT=${DATA_ROOT}"
  echo "CONFIG_DATA_PATH=${CONFIG_DATA_PATH}"
  echo "CONFIG_ALPHATRADE_PATH=${CONFIG_ALPHATRADE_PATH}"
  echo "LOBSTER_DIR=${LOBSTER_DIR}"
  echo "CHECKPOINT_DIR=${CHECKPOINT_DIR}"
  echo "RESTORE_STEP=${RESTORE_STEP:-latest}"
  if [[ "${#EVAL_EXTRA_OVERRIDES[@]}" -gt 0 ]]; then
    printf 'EVAL_EXTRA_OVERRIDES=%q ' "${EVAL_EXTRA_OVERRIDES[@]}"
    printf '\n'
  fi
  echo "EXP_FILE=${EXP_FILE}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"
  echo "SLURM_GPUS=${SLURM_GPUS:-not set}"
  echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-not set}"
} | tee "${RUN_DIR}/manifest.txt"

if [[ ! -d "${LOBSTER_DIR}" ]]; then
  echo "ERROR: LOBSTER directory does not exist: ${LOBSTER_DIR}" >&2
  exit 2
fi
if ! find "${LOBSTER_DIR}" -maxdepth 1 -type f -name '*message_10.csv' | grep -q .; then
  echo "ERROR: no *_message_10.csv files found in ${LOBSTER_DIR}" >&2
  exit 2
fi
if ! find "${LOBSTER_DIR}" -maxdepth 1 -type f -name '*orderbook_10.csv' | grep -q .; then
  echo "ERROR: no *_orderbook_10.csv files found in ${LOBSTER_DIR}" >&2
  exit 2
fi
if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "ERROR: checkpoint directory does not exist: ${CHECKPOINT_DIR}" >&2
  exit 2
fi
if [[ "${EVAL_SCRIPT}" != "gymnax_exchange/jaxrl/MARL/eval_mm_risk_sweep_all_checkpoints.py" && "${EVAL_SCRIPT}" != "gymnax_exchange/jaxrl/MARL/eval_ex_risk_sweep_all_checkpoints.py" && "${EVAL_SCRIPT}" != "gymnax_exchange/jaxrl/MARL/eval_combo_risk_sweep_all_checkpoints.py" && "${EVAL_SCRIPT}" != "gymnax_exchange/jaxrl/MARL/eval_stop_quoting_runs.py" && -n "${RESTORE_STEP:-}" && "${RESTORE_STEP}" != "latest" && "${RESTORE_STEP}" != "none" ]]; then
  if [[ ! -d "${CHECKPOINT_DIR}/${RESTORE_STEP}" ]]; then
    echo "ERROR: checkpoint step does not exist: ${CHECKPOINT_DIR}/${RESTORE_STEP}" >&2
    exit 2
  fi
fi

cat <<INFO
============================================================
JaxMARL-HFT validation job
============================================================
Run ID:             ${RUN_ID}
Job ID:             ${SLURM_JOB_ID}
Node:               $(hostname)
Started:            $(date -Is)
Repo:               ${REPO_ROOT}
Data root:          ${CONFIG_DATA_PATH}
LOBSTER dir:        ${LOBSTER_DIR}
Stock/period:       ${STOCK} / ${PERIOD}
Eval script:        ${EVAL_SCRIPT}
Hydra config:       ${CONFIG_NAME}
NUM_ENVS:           ${NUM_ENVS}
NUM_STEPS:          ${NUM_STEPS}
N_DEVICES:          ${N_DEVICES}
Restore:            ${RESTORE_PROJECT}/${RESTORE_RUN}/${RESTORE_STEP:-latest}
WandB mode/project: ${WANDB_MODE} / ${WANDB_PROJECT}
Run dir:            ${RUN_DIR}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}
============================================================
INFO

nvidia-smi

python - <<'PY'
import os
import jax
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("JAX version:", jax.__version__)
print("JAX devices:", jax.devices())
print("JAX local device count:", jax.local_device_count())
expected = int(os.environ.get("N_DEVICES", "0"))
assert jax.local_device_count() == expected, (
    f"Expected {expected} local GPU(s), got {jax.local_device_count()}"
)
print(f"OK: JAX can see {expected} GPU(s)")
PY

srun --cpu-bind=cores python -u "${EVAL_SCRIPT}" \
  --config-name="${CONFIG_NAME}" \
  hydra.run.dir=. \
  ENV_CONFIG="${ENV_CONFIG}" \
  EvalTimePeriod="${PERIOD}" \
  RESTORE_PROJECT="${RESTORE_PROJECT}" \
  RESTORE_RUN="${RESTORE_RUN}" \
  RESTORE_STEP="${RESTORE_STEP:-latest}" \
  NUM_ENVS="${NUM_ENVS}" \
  NUM_STEPS="${NUM_STEPS}" \
  NUM_UPDATES="${NUM_UPDATES}" \
  N_DEVICES="${N_DEVICES}" \
  SEED="${SEED}" \
  GRU_HIDDEN_DIM="${GRU_HIDDEN_DIM}" \
  FC_DIM_SIZE="${FC_DIM_SIZE}" \
  WANDB_MODE="${WANDB_MODE}" \
  ENTITY="${WANDB_ENTITY}" \
  PROJECT="${WANDB_PROJECT}" \
  "${EVAL_EXTRA_OVERRIDES[@]}"

echo "Finished: $(date -Is)" | tee -a "${RUN_DIR}/manifest.txt"
