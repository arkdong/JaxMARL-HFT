# JaxMARL-HFT Snellius research pipeline

Install by copying `snellius_scripts/` into `/home/adong/JaxMARL-HFT/`.

Submit the 4-H100 4096-env experiment:

```bash
cd /home/adong/JaxMARL-HFT
bash snellius_scripts/submit_train.sh snellius_scripts/experiments/h100x4_4096_8388608.env
```

Run the old-checkpoint rho_ex reference smoke eval:

```bash
cd /home/adong/JaxMARL-HFT
bash snellius_scripts/submit_eval.sh snellius_scripts/eval/rho_ex_reference_validation_smoke.env
```

Run the AS classical-control baseline:

```bash
cd /home/adong/JaxMARL-HFT
cd classical_models && uv sync --extra dev && cd ..
bash snellius_scripts/submit_as_baseline.sh snellius_scripts/experiments/as_lobster_baseline.env
```

The AS baseline activates `classical_models/.venv`, not the root JaxMARL
environment.

Run the same AS job interactively with `srun`:

```bash
cd /home/adong/JaxMARL-HFT
srun \
  --partition=cbuild \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=32 \
  --mem=240G \
  --time=12:00:00 \
  --export=ALL,EXP_FILE=snellius_scripts/experiments/as_lobster_baseline.env \
  bash snellius_scripts/jobs/run_as_baseline.sbatch
```

AS outputs are written by default to:

```text
runs/as_lobster_amzn_finite_<jobid>/results/AS/
```

To resume after calibration, edit the env file and set:

```bash
export AS_RESUME_FROM_CALIBRATION="/path/to/as_calibration.json"
```

Monitor:

```bash
bash snellius_scripts/tools/monitor.sh queue
bash snellius_scripts/tools/monitor.sh latest
```

Design:

- `00_cluster.sh`: stable Snellius/user settings only.
- `experiments/*.env`: one file per reproducible experiment.
- `submit_train.sh`: reads experiment settings and passes Slurm resources to `sbatch`.
- `submit_as_baseline.sh`: reads AS settings and passes Slurm resources to `sbatch`.
- `jobs/run_train.sbatch`: generic training body, not experiment-specific.
- `jobs/run_as_baseline.sbatch`: AS calibration, validation gamma selection, and test evaluation body.
- `runs/<experiment>_<jobid>/`: copied experiment file, git commit, pip freeze, manifest.

## Stop-quoting study: short runs, continued runs, warm starts

`experiments/stop_quoting_short.env` serves every run of the study. Penalty, seed
and run name come from the caller's environment. The training script takes
three optional settings for this (see `gymnax_exchange/jaxrl/MARL/train_control.py`):

- `STOP_AFTER_UPDATES`: end after this many PPO updates. The learning-rate
  schedule still spans the full 1,907 updates.
- `RESTORE_CHECKPOINT_DIR`, `RESTORE_STEP`, `RESTORE_MODE`: `full` continues a
  run (parameters, optimizer state, update counter); `weights` starts a new run
  from the parameters only.
- `CHECKPOINT_KEEP_PERIOD`: checkpoints at multiples of this are never deleted.

A run refuses to start in a checkpoint folder that already holds an equal or
higher step, because Orbax would skip its saves without an error. Use a new
`RUN_NAME` for a new run.

Check on the cluster first (two jobs of about ten minutes; no W&B):

```bash
export RHO_MULT_LABEL=0p5 RHO_MM=0.013881936608965653 SEED=42
export RUN_NAME=sq_smoke WANDB_MODE=disabled WANDB_PROJECT=StopQuoting-smoke WALLTIME=00:30:00
export CHECKPOINT_KEEP_PERIOD=2

# 1. Four updates, then stop.
STOP_AFTER_UPDATES=4 bash snellius_scripts/submit_train.sh snellius_scripts/experiments/stop_quoting_short.env

# 2. After job 1 has finished: continue the same run to update 6.
STOP_AFTER_UPDATES=6 \
RESTORE_CHECKPOINT_DIR=/home/adong/JaxMARL-HFT/checkpoints/MARLCheckpoints/StopQuoting-smoke/sq_smoke \
  bash snellius_scripts/submit_train.sh snellius_scripts/experiments/stop_quoting_short.env
```

Job 2 must print `[restore] mode=full, continuing after update 4` and
`Training updates 5 to 6 of a 1907-update schedule`.

One run of the sweep (500 updates, about 3.4 hours on one H100):

```bash
RHO_MULT_LABEL=1 RHO_MM=0.027763873217931306 SEED=42 \
  bash snellius_scripts/submit_train.sh snellius_scripts/experiments/stop_quoting_short.env
```

Continue a run by adding a higher `STOP_AFTER_UPDATES` and
`RESTORE_CHECKPOINT_DIR=<its checkpoint folder>` to the same command. The settings
must match the run that wrote the checkpoint, or the job stops. A warm
start uses a new `RUN_NAME`, `RESTORE_MODE=weights` and the checkpoint folder of
the run it starts from.

### Evaluating the study runs

`eval/stop_quoting_test.env` evaluates the runs named `sq_rho<label>_seed<seed>`
in `StopQuoting-jaxmarl` on the test days, at updates 250 and 500, with
`gymnax_exchange/jaxrl/MARL/eval_stop_quoting_runs.py`. It calls the thesis
evaluator `eval_checkpoint_mm_risk_baseline.py` once per checkpoint, with the
penalty taken from the run's `run_signature.json`. One job per training seed
(one H100 each), all writing into one folder:

```bash
export OUTPUT_DIR=/home/adong/JaxMARL-HFT/results/stop_quoting_eval_test
for seed in 42 44 45 46 47 48; do
  BATCH_SEEDS=${seed} bash snellius_scripts/submit_eval.sh snellius_scripts/eval/stop_quoting_test.env
done
```

`BATCH_DRY_RUN=True` lists the checkpoints that would be evaluated and starts
nothing. Each job writes, with `_seed<seed>` in the name:

- `stop_quoting_eval_summary_seed<seed>.csv`: one line per run, step and combo
  (episodes, mean traded volume, share of episodes without a trade, no-quote
  rate, penalised and base reward, penalty, squared inventory).
- `stop_quoting_episode_metrics_seed<seed>.csv`: the episode-level rows.
- `stop_quoting_eval_manifest_seed<seed>.json`: what was evaluated, what was
  read from an earlier job, and which requested checkpoints were not on disk.

A checkpoint that already has its files in `OUTPUT_DIR`, made with the same
settings, is read and not evaluated again, so a job that ran out of time can be
submitted again. A run whose folder lacks a requested step is listed as missing
and the job goes on.

The evaluation seed is 42 for every run and `BB` is evaluated before `LL`, as
in the thesis test evaluation, so the `LL` episodes are the same market windows
as in the thesis test tables. The `BB` lines do not depend on the checkpoint;
they must be identical for every run and serve as a check that all runs saw
the same episodes. `mm_sum_reward` is in the reward units of training
(`reward_scaling_quo` 10), the base reward and penalty columns are unscaled.

### Running from a second checkout

The submit scripts and job bodies change into `REPO_ROOT` (default
`/home/adong/JaxMARL-HFT`). To run a branch from another folder without touching
the main checkout, set three variables before submitting:

```bash
export REPO_ROOT=/home/adong/JaxMARL-HFT-stopquoting   # the code that runs
export DATA_ROOT=/home/adong/JaxMARL-HFT/data          # existing data
export VENV_DIR=/home/adong/JaxMARL-HFT/.venv          # existing environment
cd "${REPO_ROOT}"
```

Logs and `runs/` snapshots then go to the second checkout. Checkpoints and the
preprocessed data cache still go to the folder named by `alphatradePath` in the
environment JSON, which is `/gpfs/home4/adong/JaxMARL-HFT`.
