# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A fork of **JaxMARL-HFT** (GPU-accelerated multi-agent RL for high-frequency trading on LOBSTER limit-order-book data), extended for a bachelor thesis: *"A Controlled Study of Quadratic Risk Aversion in Multi-Agent RL for LOB Trading"*. Two agents (a market maker and an execution agent) are trained concurrently with IPPO; the thesis adds configurable quadratic risk penalties, calibration/sweep experiments over the risk coefficients `rho_mm` / `rho_ex`, held-out test evaluation, and classical Avellaneda–Stoikov (AS) / Almgren–Chriss (AC) reference baselines.

## Two separate Python environments

1. **Root JAX env** — for training/eval (`pip install "jax[cuda12]" && pip install -r requirements.txt`, Python 3.10). Always `export PYTHONPATH="$(pwd):$PYTHONPATH"` before running anything under `gymnax_exchange/`.
2. **`classical_models/` uv project** — isolated env for the AS/AC baselines: `cd classical_models && uv sync --extra dev`. Only the AC code is an installed package (`ac_benchmark`, console script `ac-benchmark`); AS runs as loose scripts.

## Common commands

### Training (IPPO)

Main entry point: `gymnax_exchange/jaxrl/MARL/ippo_rnn_JAXMARL.py` (a Hydra app over `config/rl_configs/`):

```bash
python gymnax_exchange/jaxrl/MARL/ippo_rnn_JAXMARL.py --config-name=ippo_comb WANDB_MODE="disabled"
```

Any config value can be overridden with Hydra syntax, including the thesis risk coefficients:

```bash
python gymnax_exchange/jaxrl/MARL/ippo_rnn_JAXMARL.py --config-name=ippo_comb \
  ++SWEEP_PARAMETERS=null \
  ++AGENT_CONFIGS.MarketMaking.rho_mm=0.0138819366 \
  ++AGENT_CONFIGS.Execution.rho_ex=0.00005749076
```

If a `SWEEP_PARAMETERS` section is present in the YAML and `WANDB_MODE != "disabled"`, training automatically creates a W&B sweep (entity `ark-dong-university-of-amsterdam`).

### Snellius SLURM cluster (primary way experiments are run)

```bash
bash snellius_scripts/submit_train.sh snellius_scripts/experiments/<exp>.env   # training
bash snellius_scripts/submit_eval.sh  snellius_scripts/eval/<exp>.env          # checkpoint evaluation
bash snellius_scripts/tools/monitor.sh queue|latest                            # monitor
```

Each `.env` file is one reproducible experiment (SLURM resources, config names, `RHO_MM`/`RHO_EX`, stock/period, W&B project). The sbatch bodies (`snellius_scripts/jobs/run_train.sbatch`, `run_eval.sbatch`) translate env vars into Hydra overrides and snapshot git commit + pip freeze into `runs/<exp>_<jobid>/`. Note: the sbatch scripts `cd /home/adong/JaxMARL-HFT` (symlink to this checkout at `/gpfs/home4/adong/JaxMARL-HFT`).

### Evaluation scripts (in `gymnax_exchange/jaxrl/MARL/`)

- `eval_mm_risk_sweep_all_checkpoints.py` / `eval_ex_risk_sweep_all_checkpoints.py` — batch-evaluate every rho-labelled checkpoint in a project on val/test, aggregating per-episode CSVs. Eval combos are `BB,LL,BL,LB` (Baseline/Learned pairings); the thesis headline numbers use `LL`.
- `eval_checkpoint_mm_risk_baseline.py` — single checkpoint; also computes the **rho_star calibration** (mean |base reward| / mean squared inventory over LL episodes) → `results/rho_star/rho_mm_star_LL_*.json`.
- `eval_checkpoint_rho_ex_reference.py` — the equivalent rho_ex reference calibration.

### Tests

```bash
# Root framework tests (eval metrics, config parsing, plot helpers; no GPU needed)
pytest ./tests/

# AC benchmark tests (pytest; needs `uv sync --extra dev` first)
cd classical_models && uv run pytest ac_model/tests
uv run pytest ac_model/tests/test_replay_smoke.py::test_fast_replay_matches_slow_episode_metrics  # single test

# AS baseline tests (unittest, NOT pytest)
cd classical_models && uv run python -m unittest discover -s as_model/tests
uv run python -m unittest as_model.tests.test_as_model.PureASModelTest.test_positive_gamma_quote_formula_and_finite_horizon_tau
```

`make test` runs the root tests inside Docker (Docker targets in `Makefile` are for x86_64 GPU boxes, not Snellius).

### Classical baselines (from repo root)

```bash
bash classical_models/as_model/run_lobster_as.sh    # AS: calibrate on train, pick gamma* on val, evaluate test → results/AS/
bash classical_models/ac_model/run_lobster_ac.sh    # AC: calibrate → kappa selection → test → results/AC/
```

Both consume paired LOBSTER `*_message_10.csv`/`*_orderbook_10.csv` files under `data/rawLOBSTER/AMZN/{train,val,test}/` and emit `*_for_rl_comparison.csv` for paired-by-episode comparison against the RL agents. AS can resume via `--resume-from-calibration results/AS/as_calibration.json`. There is also a SLURM path: `bash snellius_scripts/submit_as_baseline.sh ...` (uses `classical_models/.venv`, not the root env).

### Thesis plots

```bash
python scripts/generate_mm_risk_sweep_thesis_plots.py      # → results/MM_risk_sweep/thesis_plots/
python scripts/generate_exec_risk_sweep_thesis_plots.py    # → results/EX_risk_sweep/thesis_plots/
python scripts/generate_as_vs_mm_comparison_plots.py       # → results/AS_vs_MM_comparison/thesis_plots/
python classical_models/ac_model/scripts/generate_ac_thesis_plots.py
python classical_models/as_model/script/generate_as_thesis_plots.py
```

Each script's docstring lists its default input CSVs (under `runs/<eval-job>/results/...`) and writes png+pdf pairs plus a `plot_manifest.json`.

## Architecture

### Data flow

LOBSTER CSVs (`data/rawLOBSTER/<STOCK>/<PERIOD>/`) → `gymnax_exchange/jaxlobster/lobster_loader.py` (`LoadLOBSTER_resample`; first run preprocesses and caches, subsequent runs are fast) → `BaseLOBEnv` (jaxen/base_env.py; owns the JAX order book from `jaxob/` and episode windowing; pickles pre-reset states to `pre_reset_states/`) → per-agent envs → `MARLEnv` → IPPO training → orbax checkpoints → eval scripts → CSVs/plots in `runs/` and `results/`.

### Environment composition (three tiers)

- `gymnax_exchange/jaxen/base_env.py` — `BaseLOBEnv`: data + order book + replay of historical messages merged with agent orders.
- `gymnax_exchange/jaxen/mm_env.py` — `MarketMakingAgent` (also used for directional trading); `gymnax_exchange/jaxen/exec_env.py` — `ExecutionAgent`. Each defines its own observation/action spaces and reward.
- `gymnax_exchange/jaxen/marl_env.py` — `MARLEnv` composes one `BaseLOBEnv` plus a list of agent instances driven by the env JSON's `dict_of_agents_configs` / `number_of_agents_per_type`. State/param dataclasses live in `jaxen/StatesandParams.py`; config dataclasses (`MultiAgentConfig`, `Execution_EnvironmentConfig`, …) in `jaxob/jaxob_config.py`, loaded via `jaxob/config_io.py`.

### Two-layer config system

Every run combines an **env JSON** (`config/env_configs/*.json`: world config with data paths/stock/period, plus per-agent-type configs) with an **RL YAML** (`config/rl_configs/*.yaml`: PPO hyperparameters as per-agent-type lists matching `NUM_AGENTS_PER_TYPE`, W&B settings, `ENV_CONFIG` pointing at the JSON). `ippo_rnn_JAXMARL.py` merges them with OmegaConf; `SWEEP_PARAMETERS`/`AGENT_CONFIGS` overrides (including `rho_mm`, `rho_ex`) take highest precedence. The env JSON's `world_config` must have correct absolute `alphatradePath` (repo root) and `dataPath`.

### Thesis risk-penalty implementation (the core contribution)

- **Market maker**: `mm_env.py` ~lines 2588–2627. `inv_penalty` config key selects the mode (`none`/`linear`/`quadratic`/`quadratic_rho`/`threshold`); the thesis mode is `"quadratic_rho"` → `reward = reward_base_mm − rho_mm · Q_t²`. Diagnostics (`risk_penalty_mm`, `squared_inventory`, `rho_mm`, …) are threaded through the info dict.
- **Execution agent**: `exec_env.py` ~lines 1529–1766. `reward_base_ex = advantage + reward_lambda·drift`; running penalty `−rho_ex · squared_remaining_qty`, where remaining quantity is measured **before** the terminal "doom" fill. The terminal non-completion cost is already embedded via that fictional terminal fill (`doom_price_penalty`; `zeta_ex` aliases it unless set ≥ 0) — do not add it a second time. `order_execution_v3_reward.patch` at repo root documents this change set (already applied to the tree).
- Calibrated reference coefficients (rho* anchors, documented in `config/rl_configs/ippo_comb.yaml` comments): `rho_mm* = 0.027763873217931306`, `rho_ex* = 0.00011498153098582839`; sweeps run at multiples {0, 0.1/0.25, 0.5, 0.75, 1, 2, 4}×rho*.

### Checkpoints and results

- Checkpoints (orbax): `checkpoints/MARLCheckpoints/<PROJECT>/<run_name>/<step>/`. Thesis projects: `Thesis-mm-risk/rho{0,0p1,0p25,0p5,0p75,1,2,4}`, `Thesis-exec-risk/rho{0,…,4}`, `Thesis-combo-risk/combo_mm*_ex*` (16-cell grid), `Thesis-mm-risk-neutral`.
- `runs/<exp>_<jobid>/` — per-job reproducibility snapshots and raw eval output CSVs (e.g. the test-set episode metrics behind the thesis tables live under `runs/mm_risk_sweep_all_test_24327065/` and `runs/exec_risk_sweep_all_test_24335903/`).
- `results/` — final thesis artifacts: `MM_risk_sweep/` and `EX_risk_sweep/` (sweep summary CSVs + thesis plots), `rho_star/` (calibration JSONs), `risk_neutral_training/`, `AS/`, `AC/`, `baselines/` (no-trade baseline), `AS_vs_MM_comparison/`.

### Classical models (`classical_models/`)

- `ac_model/src/ac_benchmark/` — AC package. `cli.py` argparse subcommands (`run-lobster` is the thesis path: discover LOBSTER day pairs → calibrate σ/impact on train → kappa selection on val → test evaluation). `ac_policy.py` maps normalized risk aversion to `kappa_T` (×8 multiplier); `fast_replay.py` is the default vectorized replay engine, `replay.py` the slow fill-auditable one (tests assert they match). `configs/ac_amzn.yaml` is documentation only — not loaded by the CLI.
- `as_model/` — AS scripts. `script/run_as_baseline.py` calibrates σ/A/k on train, selects γ* on validation, evaluates finite-horizon AS quoting on test; pure model math in `as_model.py`, calibration in `avellaneda_stoikov_amzn.py`, replay in `lobster_as.py`.

## Gotchas

- The repo-root `as_model/` directory is stale cruft (compiled `.pyc` only, no source) — the real AS code is `classical_models/as_model/`. Root `tests/fixtures/` under it are orphaned.
- AS tests are `unittest`, AC tests are `pytest`; running `pytest` on the AS tests directory will mostly work but the documented invocation is unittest discover.
- Episode/task constants used throughout the thesis experiments: AMZN data, 4096 parallel envs, 64 decision steps per episode, execution task 600 shares, order size 10, eval on chronological train/val/test splits with frozen policies.
