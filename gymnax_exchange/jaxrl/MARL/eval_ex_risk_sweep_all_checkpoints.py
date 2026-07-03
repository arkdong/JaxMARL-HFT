"""
Sequential test eval for all execution-risk latest checkpoints.

This mirrors eval_mm_risk_sweep_all_checkpoints.py: discover rho_ex-labelled
checkpoint folders, evaluate each latest checkpoint with the frozen
single-checkpoint evaluator, then concatenate per-combo episode CSVs into one
analysis-ready episode-level CSV.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

try:
    import hydra
    from omegaconf import OmegaConf
except ModuleNotFoundError:
    hydra = None
    OmegaConf = None

from gymnax_exchange.jaxrl.MARL.exec_risk_eval_metrics import (
    EXECUTION_RISK_EPISODE_FIELDS,
)


RHO_ORDER = ["rho0", "rho0p25", "rho0p5", "rho0p75", "rho1", "rho2", "rho4"]
RHO_VALUES = {
    "rho0": 0.0,
    "rho0p25": 0.00002874538274645710,
    "rho0p5": 0.00005749076,
    "rho0p75": 0.00008623614,
    "rho1": 0.00011498153098582839,
    "rho2": 0.00022996306,
    "rho4": 0.00045992612394331356,
}
EXECUTION_TRAJECTORY_FIELDS = [
    "rho_label",
    "rho_ex",
    "step",
    "mean_quant_left_before_terminal",
    "q25",
    "q75",
    "ci95_low",
    "ci95_high",
    "n",
]

def _to_container(x: Any) -> Dict[str, Any]:
    if OmegaConf is None:
        raise ModuleNotFoundError("omegaconf")
    return OmegaConf.to_container(x, resolve=True)  # type: ignore[return-value]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _read_env_world_config(env_config_path: Path) -> Dict[str, Any]:
    with env_config_path.open() as f:
        data = json.load(f)
    return data.get("world_config", {})


def _resolve_eval_period(config: Dict[str, Any], env_config_path: Path) -> str:
    world_config = _read_env_world_config(env_config_path)
    env_period = str(world_config.get("timePeriod", "") or "").strip()
    requested_periods = [
        str(config.get("EvalTimePeriod", "") or "").strip(),
        str(config.get("TimePeriod", "") or "").strip(),
    ]
    requested = next((period for period in requested_periods if period), "")

    if requested and env_period and requested != env_period:
        raise ValueError(
            "Eval split mismatch: "
            f"ENV_CONFIG world_config.timePeriod={env_period!r}, "
            f"but TimePeriod/EvalTimePeriod requested {requested!r}. "
            "Use the matching environment JSON or set PERIOD to the same split."
        )

    return requested or env_period or "val"


def _parse_run_list(value: Any) -> List[str]:
    if value is None or value == "":
        return list(RHO_ORDER)
    if isinstance(value, str):
        runs = [item.strip() for item in value.split(",") if item.strip()]
    else:
        runs = [str(item).strip() for item in value if str(item).strip()]

    unknown = [run for run in runs if run not in RHO_VALUES]
    if unknown:
        raise ValueError(f"Unknown BATCH_RUNS entries: {unknown}. Known runs: {RHO_ORDER}")
    return runs


def _latest_checkpoint_step(run_dir: Path) -> int:
    steps = sorted(
        int(path.name)
        for path in run_dir.iterdir()
        if path.is_dir() and path.name.isdigit()
    )
    if not steps:
        raise FileNotFoundError(f"No numeric checkpoint step directories found in {run_dir}")
    return steps[-1]


def _hydra_quote_string(value: Any) -> str:
    text = str(value)
    if "'" in text:
        raise ValueError(f"Cannot safely single-quote Hydra string override: {text!r}")
    return f"'{text}'"


def _discover_runs(config: Dict[str, Any], repo_root: Path) -> List[Dict[str, Any]]:
    env_config = repo_root / str(config["ENV_CONFIG"])
    world_config = _read_env_world_config(env_config)

    checkpoint_root_value = str(config.get("CHECKPOINT_ROOT") or "").strip()
    if checkpoint_root_value:
        checkpoint_root = Path(checkpoint_root_value)
    else:
        alphatrade_path = Path(world_config.get("alphatradePath", repo_root))
        checkpoint_root = alphatrade_path / "checkpoints" / "MARLCheckpoints"

    restore_project = str(config["RESTORE_PROJECT"])
    project_dir = checkpoint_root / restore_project
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint project directory does not exist: {project_dir}")

    runs = []
    skipped_existing = sorted(
        path.name for path in project_dir.iterdir() if path.is_dir() and path.name not in RHO_VALUES
    )
    if skipped_existing:
        print("[ex-risk all-checkpoint eval] ignoring unknown checkpoint folders:", skipped_existing)

    for run_name in _parse_run_list(config.get("BATCH_RUNS")):
        run_dir = project_dir / run_name
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Expected checkpoint run directory does not exist: {run_dir}")
        latest_step = _latest_checkpoint_step(run_dir)
        runs.append(
            {
                "restore_project": restore_project,
                "restore_run": run_name,
                "rho_ex": RHO_VALUES[run_name],
                "checkpoint_dir": str(run_dir),
                "checkpoint_step": latest_step,
            }
        )
    return runs


def _single_eval_command(
    config: Dict[str, Any],
    repo_root: Path,
    run: Dict[str, Any],
    output_dir: Path,
) -> List[str]:
    script = repo_root / "gymnax_exchange" / "jaxrl" / "MARL" / "eval_checkpoint_mm_risk_baseline.py"
    cmd = [
        sys.executable,
        str(script),
        "--config-name=eval_mm_risk_sweep_baseline",
        "hydra.run.dir=.",
        f"ENV_CONFIG={config['ENV_CONFIG']}",
        f"TimePeriod={config['TimePeriod']}",
        f"EvalTimePeriod={config['EvalTimePeriod']}",
        f"RESTORE_PROJECT={run['restore_project']}",
        f"RESTORE_RUN={run['restore_run']}",
        f"RESTORE_STEP={run['checkpoint_step']}",
        f"CHECKPOINT_DIR={run['checkpoint_dir']}",
        f"CHECKPOINT_STEP={run['checkpoint_step']}",
        f"OUTPUT_DIR={output_dir}",
        f"NUM_ENVS={config['NUM_ENVS']}",
        f"NUM_STEPS={config['NUM_STEPS']}",
        f"NUM_STEPS_EVAL={config.get('NUM_STEPS_EVAL', config['NUM_STEPS'])}",
        f"NUM_UPDATES={config.get('NUM_UPDATES', 1)}",
        f"N_DEVICES={config['N_DEVICES']}",
        f"SEED={config['SEED']}",
        f"GRU_HIDDEN_DIM={config['GRU_HIDDEN_DIM']}",
        f"FC_DIM_SIZE={config['FC_DIM_SIZE']}",
        f"WANDB_MODE={config.get('WANDB_MODE', 'disabled')}",
        f"ENTITY={config.get('ENTITY', '')}",
        f"PROJECT={config.get('PROJECT', 'Thesis-exec-risk-eval')}",
        f"AGENT_CONFIGS.Execution.rho_ex={run['rho_ex']}",
        f"EVAL_COMBOS={_hydra_quote_string(config.get('EVAL_COMBOS', 'BB,LL,BL,LB'))}",
        f"DETERMINISTIC_EVAL={config.get('DETERMINISTIC_EVAL', False)}",
    ]
    if _as_bool(config.get("EXPORT_EXEC_TRAJECTORY", False)):
        cmd.extend(
            [
                f"EXPORT_EXEC_TRAJECTORY={config.get('EXPORT_EXEC_TRAJECTORY', True)}",
                "EXPORT_EXEC_TRAJECTORY_COMBO="
                f"{_hydra_quote_string(config.get('EXPORT_EXEC_TRAJECTORY_COMBO', 'LL'))}",
            ]
        )
    return cmd


def _load_summary(run_output_dir: Path, checkpoint_step: int) -> Dict[str, Any]:
    summary_path = run_output_dir / f"mm_risk_sweep_baseline_summary_step_{checkpoint_step}.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Expected summary JSON was not created: {summary_path}")
    with summary_path.open() as f:
        summary = json.load(f)
    summary["source_summary_json"] = str(summary_path)
    return summary


def _read_episode_rows(summary: Dict[str, Any], run: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for combo, combo_result in summary["combo_results"].items():
        source_csv = Path(combo_result["episode_csv"])
        if not source_csv.is_file():
            raise FileNotFoundError(f"Expected episode CSV was not created: {source_csv}")

        with source_csv.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row["restore_project"] = run["restore_project"]
                row["restore_run"] = run["restore_run"]
                row["rho_ex"] = str(run["rho_ex"])
                row["checkpoint_step"] = str(run["checkpoint_step"])
                row["combo"] = row.get("combo") or combo
                row["source_summary_json"] = summary["source_summary_json"]
                row["source_episode_csv"] = str(source_csv)
                rows.append(row)
    return rows


def _read_trajectory_rows(
    summary: Dict[str, Any],
    run: Dict[str, Any],
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    export_combo = str(config.get("EXPORT_EXEC_TRAJECTORY_COMBO", "LL")).upper()
    combo_result = summary.get("combo_results", {}).get(export_combo, {})
    source_csv = combo_result.get("execution_trajectory_csv")
    if not source_csv:
        return []

    source_path = Path(str(source_csv))
    if not source_path.is_file():
        raise FileNotFoundError(f"Expected trajectory CSV was not created: {source_path}")

    rows: List[Dict[str, Any]] = []
    with source_path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = [
            field
            for field in EXECUTION_TRAJECTORY_FIELDS
            if field not in (reader.fieldnames or [])
        ]
        if missing:
            raise ValueError(f"{source_path} is missing trajectory fields: {missing}")
        for row in reader:
            row["rho_label"] = run["restore_run"]
            row["rho_ex"] = str(run["rho_ex"])
            rows.append({field: row.get(field, "") for field in EXECUTION_TRAJECTORY_FIELDS})
    return rows


def _fieldnames(rows: Iterable[Dict[str, Any]]) -> List[str]:
    preferred = [
        "restore_project",
        "restore_run",
        "rho_ex",
        "rho_mm",
        "checkpoint_step",
        "combo",
        "env_index",
        "completed_episode_count",
        "mm_sum_reward",
        "mm_mean_reward",
        "exe_sum_reward",
        "exe_mean_reward",
        *EXECUTION_RISK_EPISODE_FIELDS,
        "mm_final_portfolio_value",
        "mm_final_total_pnl",
        "mm_mean_inventory",
        "mm_abs_inventory_mean",
        "mm_inventory_std",
        "mm_sum_abs_reward_base",
        "mm_sum_squared_inventory",
        "mm_rho_star_episode",
        "bid_distance_from_best",
        "ask_distance_from_best",
        "quote_skew",
        "posted_bid_price",
        "posted_ask_price",
        "buyQuant",
        "sellQuant",
        "cancel_count",
        "replacement_count",
        "market_share",
        "final_portfolio_value",
        "mean_portfolio_value",
        "std_portfolio_value",
        "max_drawdown_portfolio_value",
        "sum_reward_base_mm",
        "sum_abs_reward_base_mm",
        "sum_risk_penalty_mm",
        "mean_squared_inventory",
        "max_abs_inventory",
        "mean_abs_inventory",
        "no_trade_rate_mm",
        "order_submission_rate_mm",
        "mean_bid_distance_from_best",
        "mean_ask_distance_from_best",
        "mean_quote_skew",
        "mean_market_share",
        "mean_posted_bid_price",
        "mean_posted_ask_price",
        "final_posted_bid_price",
        "final_posted_ask_price",
        "mean_bid_quant",
        "mean_ask_quant",
        "sum_bid_quant",
        "sum_ask_quant",
        "sum_buyQuant",
        "sum_sellQuant",
        "mean_buyQuant",
        "mean_sellQuant",
        "sum_cancel_count",
        "sum_replacement_count",
        "mean_cancel_count",
        "mean_replacement_count",
        "exe_sum_revenue_direction_normalised",
        "exe_mean_revenue_direction_normalised",
        "exe_final_quant_left",
        "exe_sum_doom_quant",
        "exe_terminal_doom_quant",
        "source_summary_json",
        "source_episode_csv",
    ]
    seen = set()
    for row in rows:
        seen.update(row.keys())

    ordered_preferred = []
    for name in preferred:
        if name in seen and name not in ordered_preferred:
            ordered_preferred.append(name)
    return ordered_preferred + sorted(seen - set(ordered_preferred))


def _write_aggregate_csv(output_dir: Path, filename: str, rows: List[Dict[str, Any]]) -> Path:
    output_path = output_dir / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = _fieldnames(rows)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in names})
    return output_path


def _write_trajectory_csv(output_dir: Path, rows: List[Dict[str, Any]]) -> Path:
    output_path = output_dir / "exec_risk_sweep_ll_remaining_trajectory.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    order = {label: idx for idx, label in enumerate(RHO_ORDER)}
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            order.get(str(row.get("rho_label", "")), len(order)),
            int(float(row.get("step", 0) or 0)),
        ),
    )
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXECUTION_TRAJECTORY_FIELDS)
        writer.writeheader()
        for row in ordered_rows:
            writer.writerow({field: row.get(field, "") for field in EXECUTION_TRAJECTORY_FIELDS})
    return output_path


def _write_manifest(
    output_dir: Path,
    runs: List[Dict[str, Any]],
    aggregate_csv: Path,
    trajectory_csv: Path | None,
    config: Dict[str, Any],
) -> Path:
    path = output_dir / "exec_risk_sweep_all_manifest.json"
    payload = {
        "schema_version": 1,
        "purpose": "exec_risk_sweep_all_latest_checkpoint_eval",
        "time_period": config.get("TimePeriod", config.get("EvalTimePeriod")),
        "env_config": config.get("ENV_CONFIG"),
        "aggregate_episode_csv": str(aggregate_csv),
        "aggregate_trajectory_csv": str(trajectory_csv) if trajectory_csv is not None else None,
        "runs": runs,
    }
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return path


def _main_impl(cfg) -> None:
    config = _to_container(cfg)
    repo_root = _repo_root()
    env_config_path = repo_root / str(config["ENV_CONFIG"])
    eval_period = _resolve_eval_period(config, env_config_path)
    config["TimePeriod"] = eval_period
    config["EvalTimePeriod"] = eval_period

    output_dir = Path(str(config["OUTPUT_DIR"]))
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    per_checkpoint_dir = output_dir / "per_checkpoint"

    runs = _discover_runs(config, repo_root)
    print("[ex-risk all-checkpoint eval] eval timePeriod:", config["TimePeriod"])
    print("[ex-risk all-checkpoint eval] env config:", config["ENV_CONFIG"])
    print("[ex-risk all-checkpoint eval] discovered runs:")
    for run in runs:
        print(
            "  "
            f"{run['restore_run']}: step={run['checkpoint_step']} "
            f"rho_ex={run['rho_ex']} dir={run['checkpoint_dir']}"
        )

    if _as_bool(config.get("BATCH_DRY_RUN", False)):
        print("[ex-risk all-checkpoint eval] dry run requested; no evaluations will be launched.")
        return

    all_rows: List[Dict[str, Any]] = []
    all_trajectory_rows: List[Dict[str, Any]] = []
    for run in runs:
        run_output_dir = per_checkpoint_dir / run["restore_run"]
        run_output_dir.mkdir(parents=True, exist_ok=True)
        cmd = _single_eval_command(config, repo_root, run, run_output_dir)
        print("[ex-risk all-checkpoint eval] running:", " ".join(cmd))
        subprocess.run(cmd, cwd=repo_root, check=True)
        summary = _load_summary(run_output_dir, int(run["checkpoint_step"]))
        all_rows.extend(_read_episode_rows(summary, run))
        if _as_bool(config.get("EXPORT_EXEC_TRAJECTORY", False)):
            all_trajectory_rows.extend(_read_trajectory_rows(summary, run, config))

    aggregate_name = str(
        config.get("AGGREGATE_EPISODE_CSV") or "exec_risk_sweep_all_episode_metrics.csv"
    )
    aggregate_csv = _write_aggregate_csv(output_dir, aggregate_name, all_rows)
    trajectory_csv = (
        _write_trajectory_csv(output_dir, all_trajectory_rows)
        if all_trajectory_rows
        else None
    )
    manifest_path = _write_manifest(output_dir, runs, aggregate_csv, trajectory_csv, config)

    print("[ex-risk all-checkpoint eval] wrote", aggregate_csv)
    if trajectory_csv is not None:
        print("[ex-risk all-checkpoint eval] wrote", trajectory_csv)
    print("[ex-risk all-checkpoint eval] wrote", manifest_path)
    print("[ex-risk all-checkpoint eval] aggregate rows:", len(all_rows))
    if all_trajectory_rows:
        print("[ex-risk all-checkpoint eval] trajectory rows:", len(all_trajectory_rows))


if hydra is not None:

    @hydra.main(
        version_base="1.3",
        config_path="../../../config/rl_configs",
        config_name="eval_mm_risk_sweep_baseline",
    )
    def main(cfg) -> None:
        _main_impl(cfg)

else:

    def main(_cfg=None) -> None:
        raise ModuleNotFoundError("hydra")


if __name__ == "__main__":
    main()
