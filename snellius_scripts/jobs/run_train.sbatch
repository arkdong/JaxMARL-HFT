#!/bin/bash
# Generic JaxMARL-HFT training job. Submit through snellius_scripts/submit_train.sh.
set -euo pipefail

cd "${REPO_ROOT:-/home/adong/JaxMARL-HFT}"

source snellius_scripts/00_cluster.sh
if [[ -z "${EXP_FILE:-}" ]]; then
  echo "ERROR: EXP_FILE is not set. Use snellius_scripts/submit_train.sh." >&2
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

LOBSTER_DIR="${DATA_ROOT}/rawLOBSTER/${STOCK}/${PERIOD}"
RUN_ID="${EXP_NAME}_${SLURM_JOB_ID}"
RUN_DIR="${RUN_ROOT}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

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
  echo "LOBSTER_DIR=${LOBSTER_DIR}"
  echo "EXP_FILE=${EXP_FILE}"
  echo "RUN_NAME=${RUN_NAME:-not set}"
  echo "RHO_MM=${RHO_MM:-not set}"
  echo "RHO_EX=${RHO_EX:-not set}"
  echo "SEED=${SEED:-not set}"
  echo "STOP_AFTER_UPDATES=${STOP_AFTER_UPDATES:-not set}"
  echo "RESTORE_CHECKPOINT_DIR=${RESTORE_CHECKPOINT_DIR:-not set}"
  echo "RESTORE_MODE=${RESTORE_MODE:-not set}"
  echo "RESTORE_STEP=${RESTORE_STEP:-not set}"
  echo "EXTRA_HYDRA_OVERRIDES=${EXTRA_HYDRA_OVERRIDES:-not set}"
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

cat <<INFO
============================================================
JaxMARL-HFT training job
============================================================
Run ID:             ${RUN_ID}
Job ID:             ${SLURM_JOB_ID}
Node:               $(hostname)
Started:            $(date -Is)
Repo:               ${REPO_ROOT}
Data root:          ${DATA_ROOT}
LOBSTER dir:        ${LOBSTER_DIR}
Stock/period:       ${STOCK} / ${PERIOD}
Train script:       ${TRAIN_SCRIPT}
Hydra config:       ${CONFIG_NAME}
Run name:           ${RUN_NAME:-not set}
RHO_MM/RHO_EX:      ${RHO_MM:-not set} / ${RHO_EX:-not set}
NUM_ENVS:           ${NUM_ENVS}
NUM_STEPS:          ${NUM_STEPS}
TOTAL_TIMESTEPS:    ${TOTAL_TIMESTEPS}
Expected updates:   $(( TOTAL_TIMESTEPS / NUM_STEPS / NUM_ENVS ))
N_DEVICES:          ${N_DEVICES}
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

HYDRA_OVERRIDES=(
  "++WANDB_MODE=${WANDB_MODE}"
  "++ENTITY=${WANDB_ENTITY}"
  "++PROJECT=${WANDB_PROJECT}"
  "++ENV_CONFIG=${ENV_CONFIG}"
  "++TimePeriod=${PERIOD}"
  "++NUM_ENVS=${NUM_ENVS}"
  "++NUM_STEPS=${NUM_STEPS}"
  "++TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS}"
  "++N_DEVICES=${N_DEVICES}"
  "++Timing=${TIMING}"
  "++SEED=${SEED}"
)

if [[ -n "${RUN_NAME:-}" ]]; then
  HYDRA_OVERRIDES+=("++RUN_NAME=${RUN_NAME}")
fi

if [[ -n "${RHO_MM:-}" || -n "${RHO_EX:-}" ]]; then
  if [[ -z "${RHO_MM:-}" || -z "${RHO_EX:-}" ]]; then
    echo "ERROR: RHO_MM and RHO_EX must be set together." >&2
    exit 2
  fi
  HYDRA_OVERRIDES+=(
    "++SWEEP_PARAMETERS=null"
    "++AGENT_CONFIGS.MarketMaking.rho_mm=${RHO_MM}"
    "++AGENT_CONFIGS.Execution.rho_ex=${RHO_EX}"
  )
fi

# Optional stop-early and restore settings (gymnax_exchange/jaxrl/MARL/train_control.py).
if [[ -n "${STOP_AFTER_UPDATES:-}" ]]; then
  HYDRA_OVERRIDES+=("++STOP_AFTER_UPDATES=${STOP_AFTER_UPDATES}")
fi
if [[ -n "${CHECKPOINT_KEEP_PERIOD:-}" ]]; then
  HYDRA_OVERRIDES+=("++CHECKPOINT_KEEP_PERIOD=${CHECKPOINT_KEEP_PERIOD}")
fi
if [[ -n "${RESTORE_CHECKPOINT_DIR:-}" ]]; then
  if [[ ! -d "${RESTORE_CHECKPOINT_DIR}" ]]; then
    echo "ERROR: RESTORE_CHECKPOINT_DIR does not exist: ${RESTORE_CHECKPOINT_DIR}" >&2
    exit 2
  fi
  HYDRA_OVERRIDES+=(
    "++RESTORE_CHECKPOINT_DIR=${RESTORE_CHECKPOINT_DIR}"
    "++RESTORE_MODE=${RESTORE_MODE:-full}"
    "++RESTORE_STEP=${RESTORE_STEP:-latest}"
  )
  if [[ -n "${RESTORE_ALLOW_UNVERIFIED:-}" ]]; then
    HYDRA_OVERRIDES+=("++RESTORE_ALLOW_UNVERIFIED=${RESTORE_ALLOW_UNVERIFIED}")
  fi
fi

# >>> extra overrides
# Optional further Hydra overrides, separated by spaces, for settings this script
# has no variable for, for example EXTRA_HYDRA_OVERRIDES="++ENT_COEF=[0.05,0.01]".
# Each entry must have the form ++KEY=value and must not name a key set above,
# so that it cannot silently replace the seed, the penalty or the restore settings.
if [[ -n "${EXTRA_HYDRA_OVERRIDES:-}" ]]; then
  read -r -a EXTRA_OVERRIDE_LIST <<< "${EXTRA_HYDRA_OVERRIDES}"
  for extra in "${EXTRA_OVERRIDE_LIST[@]}"; do
    if [[ ! "${extra}" =~ ^\+\+[A-Za-z_][A-Za-z0-9_.]*=.+$ ]]; then
      echo "ERROR: EXTRA_HYDRA_OVERRIDES entry is not of the form ++KEY=value: ${extra}" >&2
      exit 2
    fi
    for existing in "${HYDRA_OVERRIDES[@]}"; do
      if [[ "${existing%%=*}" == "${extra%%=*}" ]]; then
        echo "ERROR: EXTRA_HYDRA_OVERRIDES sets ${extra%%=*}, which this script already sets (${existing})." >&2
        exit 2
      fi
    done
    HYDRA_OVERRIDES+=("${extra}")
  done
fi
# <<< extra overrides

printf 'Hydra overrides:\n'
printf '  %q\n' "${HYDRA_OVERRIDES[@]}"

srun --cpu-bind=cores python -u "${TRAIN_SCRIPT}" \
  --config-name="${CONFIG_NAME}" \
  "${HYDRA_OVERRIDES[@]}"

echo "Finished: $(date -Is)" | tee -a "${RUN_DIR}/manifest.txt"
