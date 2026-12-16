"""
Evaluation of the stop-quoting study runs.

The study trains runs named ``sq_rho<label>_seed<seed>`` in one checkpoint
project (``StopQuoting-jaxmarl``) and keeps the checkpoints of several updates
(250 and 500). This script evaluates every such checkpoint with the existing
single-checkpoint evaluator ``eval_checkpoint_mm_risk_baseline.py`` and writes

* one episode-level CSV with all runs, steps and combos, and
* one small summary CSV with one line per run, step and combo.

It differs from ``eval_mm_risk_sweep_all_checkpoints.py`` in three ways: run
names carry a seed, several steps per run are evaluated instead of the latest
one, and a checkpoint that was already evaluated into the same output folder
is not evaluated again, so a job that ran out of time can be resubmitted.

The thesis evaluation scripts are not changed by this file.
"""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import hydra

from gymnax_exchange.jaxrl.MARL.eval_mm_risk_sweep_all_checkpoints import (
    _as_bool,
    _load_summary,
    _read_env_world_config,
    _read_episode_rows,
    _repo_root,
    _resolve_eval_period,
    _single_eval_command,
    _to_container,
    _write_aggregate_csv,
)


# Calibrated reference coefficient of the thesis (see ippo_comb.yaml).
RHO_MM_STAR = 0.027763873217931306

RUN_NAME_RE = re.compile(r"^sq_rho(?P<label>\d+(?:p\d+)?)_seed(?P<seed>\d+)$")

SIGNATURE_FILE = "run_signature.json"

# Episode columns averaged into the summary CSV: (summary name, episode column).
SUMMARY_MEANS: Tuple[Tuple[str, str], ...] = (
    ("mean_reward_mm", "mm_sum_reward"),
    ("mean_base_reward_mm", "sum_reward_base_mm"),
    ("mean_risk_penalty_mm", "sum_risk_penalty_mm"),
    ("mean_sum_abs_base_reward_mm", "mm_sum_abs_reward_base"),
    ("mean_sum_squared_inventory", "mm_sum_squared_inventory"),
    ("mean_abs_inventory", "mean_abs_inventory"),
    ("mean_final_total_pnl", "mm_final_total_pnl"),
    ("mean_no_quote_rate", "no_trade_rate_mm"),
    ("mean_buy_volume", "sum_buyQuant"),
    ("mean_sell_volume", "sum_sellQuant"),
    ("mean_replacement_count", "sum_replacement_count"),
    ("mean_reward_exe", "exe_sum_reward"),
)

SUMMARY_FIELDS: Tuple[str, ...] = (
    "restore_project",
    "restore_run",
    "rho_label",
    "rho_multiple",
    "rho_mm",
    "seed",
    "checkpoint_step",
    "combo",
    "time_period",
    "n_episodes",
    "mean_traded_volume",
    "std_traded_volume",
    "share_episodes_without_trade",
    "std_reward_mm",
    *(name for name, _column in SUMMARY_MEANS),
)


def label_to_multiple(label: str) -> float:
    """``0p25`` -> 0.25, ``1`` -> 1.0."""
    return float(label.replace("p", "."))


def parse_run_name(name: str) -> Optional[Dict[str, Any]]:
    """Split ``sq_rho<label>_seed<seed>``. Returns None for any other name."""
    match = RUN_NAME_RE.match(name)
    if match is None:
        return None
    label = match.group("label")
    multiple = label_to_multiple(label)
    return {
        "restore_run": name,
        "rho_label": label,
        "rho_multiple": multiple,
        "rho_mm": multiple * RHO_MM_STAR,
        "seed": int(match.group("seed")),
    }


def parse_int_list(value: Any) -> List[int]:
    """``"250,500"``, ``[250, 500]`` or ``250`` -> [250, 500]. Empty -> []."""
    if value is None or value == "":
        return []
    if isinstance(value, (int, float)):
        return [int(value)]
    if isinstance(value, str):
        items: Iterable[Any] = value.split(",")
    else:
        items = value
    return [int(str(item).strip()) for item in items if str(item).strip()]


def parse_name_list(value: Any) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        items: Iterable[Any] = value.split(",")
    else:
        items = value
    return [str(item).strip() for item in items if str(item).strip()]


def read_signature(run_dir: Path) -> Optional[Dict[str, Any]]:
    """The settings stored by the training run, or None if there are none."""
    path = run_dir / SIGNATURE_FILE
    if not path.is_file():
        return None
    try:
        with path.open() as f:
            signature = json.load(f)
    except (OSError, ValueError):
        return None
    return signature if isinstance(signature, dict) else None


def signature_rho_mm(signature: Optional[Dict[str, Any]]) -> Optional[float]:
    """The market-maker coefficient in a run signature.

    ``train_control.run_signature`` stores it as ``<agent type>.rho_mm``.
    Returns None unless the signature names exactly one distinct value.
    """
    if not signature:
        return None
    values = sorted(
        {
            float(value)
            for key, value in signature.items()
            if (key == "rho_mm" or key.endswith(".rho_mm"))
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
    )
    return values[0] if len(values) == 1 else None


def resolve_rho_mm(parsed: Dict[str, Any], run_dir: Path) -> float:
    """The coefficient to evaluate a run with, after checking its folder.

    The value stored by the training run wins, so the reported penalty is the
    one the policy was trained on. It must agree with the label in the run
    name, within the tolerance the training job itself applies
    (``stop_quoting_short.env``), and the stored seed must be the seed in the
    name. A disagreement means the folder does not hold what its name says.
    A run without a signature file is evaluated at label x rho*.
    """
    from_label = float(parsed["rho_mm"])
    signature = read_signature(run_dir)
    if signature is None:
        return from_label

    stored_seed = signature.get("SEED")
    if stored_seed is not None and int(stored_seed) != int(parsed["seed"]):
        raise ValueError(
            f"{run_dir.name}: the run name says seed {parsed['seed']}, "
            f"but {SIGNATURE_FILE} says {stored_seed}."
        )

    from_signature = signature_rho_mm(signature)
    if from_signature is None:
        return from_label
    if abs(from_signature - from_label) > 1e-8 * RHO_MM_STAR:
        raise ValueError(
            f"{run_dir.name}: the run name says rho_mm={from_label!r} "
            f"({parsed['rho_label']} x rho*), but {SIGNATURE_FILE} says {from_signature!r}."
        )
    return from_signature


def discover_checkpoints(
    project_dir: Path,
    steps: Sequence[int],
    only_runs: Sequence[str] = (),
    only_seeds: Sequence[int] = (),
    restore_project: str = "",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """List the checkpoints to evaluate.

    Returns ``(found, missing)``. ``found`` has one entry per run and step whose
    step folder exists; ``missing`` names the run and step pairs that were asked
    for and are not on disk. Folders whose names are not study run names are
    ignored. Asking by name for a run that does not exist is an error.
    """
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint project directory does not exist: {project_dir}")
    if not steps:
        raise ValueError("No checkpoint steps were requested (BATCH_STEPS is empty).")

    parsed_runs: Dict[str, Dict[str, Any]] = {}
    ignored: List[str] = []
    for path in sorted(project_dir.iterdir()):
        if not path.is_dir():
            continue
        parsed = parse_run_name(path.name)
        if parsed is None:
            ignored.append(path.name)
        else:
            parsed_runs[path.name] = parsed
    if ignored:
        print("[stop-quoting eval] ignoring folders that are not study runs:", ignored)

    unknown = [name for name in only_runs if name not in parsed_runs]
    if unknown:
        raise FileNotFoundError(
            f"BATCH_RUNS names runs that are not in {project_dir}: {unknown}"
        )

    selected = [
        parsed
        for name, parsed in parsed_runs.items()
        if (not only_runs or name in only_runs)
        and (not only_seeds or parsed["seed"] in only_seeds)
    ]
    selected.sort(key=lambda run: (run["seed"], run["rho_multiple"]))

    found: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    for parsed in selected:
        run_dir = project_dir / parsed["restore_run"]
        rho_mm = resolve_rho_mm(parsed, run_dir)
        for step in steps:
            entry = {
                "restore_project": restore_project or project_dir.name,
                "restore_run": parsed["restore_run"],
                "rho_label": parsed["rho_label"],
                "rho_multiple": parsed["rho_multiple"],
                "rho_mm": rho_mm,
                "seed": parsed["seed"],
                "inv_penalty": "quadratic_rho",
                "checkpoint_dir": str(run_dir),
                "checkpoint_step": int(step),
            }
            if (run_dir / str(int(step))).is_dir():
                found.append(entry)
            else:
                missing.append(entry)
    return found, missing


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _mean(values: Sequence[float]) -> Any:
    return sum(values) / len(values) if values else ""


def _std(values: Sequence[float]) -> Any:
    if len(values) < 2:
        return ""
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def summarise_episode_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Averages over the episodes of one run, step and combo.

    Traded volume of an episode is the number of shares the market maker bought
    plus the number it sold (``sum_buyQuant + sum_sellQuant``), not counting the
    forced unwind at the end of the episode. Empty and non-finite cells are left
    out of the average of their column.
    """
    volumes: List[float] = []
    for row in rows:
        buy = _to_float(row.get("sum_buyQuant"))
        sell = _to_float(row.get("sum_sellQuant"))
        if buy is not None and sell is not None:
            volumes.append(buy + sell)

    rewards = [v for v in (_to_float(row.get("mm_sum_reward")) for row in rows) if v is not None]

    summary: Dict[str, Any] = {
        "n_episodes": len(rows),
        "mean_traded_volume": _mean(volumes),
        "std_traded_volume": _std(volumes),
        "share_episodes_without_trade": (
            sum(1 for v in volumes if v <= 0.0) / len(volumes) if volumes else ""
        ),
        "std_reward_mm": _std(rewards),
    }
    for name, column in SUMMARY_MEANS:
        values = [v for v in (_to_float(row.get(column)) for row in rows) if v is not None]
        summary[name] = _mean(values)
    return summary


def summary_rows(
    episode_rows: Sequence[Dict[str, Any]],
    run: Dict[str, Any],
    time_period: str,
) -> List[Dict[str, Any]]:
    """One summary line per combo for the episode rows of one checkpoint."""
    by_combo: Dict[str, List[Dict[str, Any]]] = {}
    for row in episode_rows:
        by_combo.setdefault(str(row.get("combo", "")), []).append(row)

    out = []
    for combo, rows in by_combo.items():
        line = {
            "restore_project": run["restore_project"],
            "restore_run": run["restore_run"],
            "rho_label": run["rho_label"],
            "rho_multiple": run["rho_multiple"],
            "rho_mm": run["rho_mm"],
            "seed": run["seed"],
            "checkpoint_step": run["checkpoint_step"],
            "combo": combo,
            "time_period": time_period,
        }
        line.update(summarise_episode_rows(rows))
        out.append(line)
    return out


def write_summary_csv(path: Path, lines: Sequence[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        for line in lines:
            writer.writerow({name: line.get(name, "") for name in SUMMARY_FIELDS})
    return path


def requested_combos(value: Any) -> List[str]:
    return [combo.upper() for combo in parse_name_list(value or "BB,LL")]


def expected_settings(config: Dict[str, Any], run: Dict[str, Any]) -> Dict[str, Any]:
    """What the summary of an earlier evaluation must say to be reused."""
    return {
        "checkpoint_dir": str(run["checkpoint_dir"]),
        "env_config": str(config.get("ENV_CONFIG")),
        "time_period": str(config.get("TimePeriod")),
        "num_envs": int(config["NUM_ENVS"]),
        "num_steps_eval": int(config.get("NUM_STEPS_EVAL", config["NUM_STEPS"])),
        "deterministic_eval": _as_bool(config.get("DETERMINISTIC_EVAL", False)),
        "rho_mm": float(run["rho_mm"]),
    }


def existing_summary(
    run_output_dir: Path,
    checkpoint_step: int,
    combos: Sequence[str],
    expected: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """The summary of an earlier evaluation of this checkpoint, if it can be reused.

    It can be reused when the summary JSON exists, holds exactly the requested
    combos in the requested order (the order decides the random keys, and so
    the episodes), names episode CSVs that are all on disk, and was made with
    the settings in ``expected``. The evaluation seed is not stored in the
    summary and is therefore not compared.
    """
    try:
        summary = _load_summary(run_output_dir, checkpoint_step)
    except (FileNotFoundError, ValueError):
        return None
    combo_results = summary.get("combo_results")
    if not isinstance(combo_results, dict):
        return None
    evaluated = summary.get("eval_combos")
    if not isinstance(evaluated, list):
        evaluated = list(combo_results)
    if [str(c) for c in evaluated] != list(combos) or sorted(combo_results) != sorted(combos):
        return None
    for combo_result in combo_results.values():
        if not Path(str(combo_result.get("episode_csv", ""))).is_file():
            return None

    for key, value in (expected or {}).items():
        if key == "rho_mm":
            learned = summary.get("learned_agent_configs") or {}
            stored = (learned.get("MarketMaking") or {}).get("rho_mm")
            if stored is None or float(stored) != float(value):
                return None
        elif summary.get(key) != value:
            return None
    return summary


def _write_manifest(
    output_dir: Path,
    found: List[Dict[str, Any]],
    missing: List[Dict[str, Any]],
    reused: List[Dict[str, Any]],
    aggregate_csv: Path,
    summary_csv: Path,
    config: Dict[str, Any],
    filename: str,
) -> Path:
    path = output_dir / filename
    payload = {
        "schema_version": 1,
        "purpose": "stop_quoting_study_checkpoint_eval",
        "time_period": config.get("TimePeriod"),
        "env_config": config.get("ENV_CONFIG"),
        "eval_seed": config.get("SEED"),
        "eval_combos": requested_combos(config.get("EVAL_COMBOS")),
        "steps": parse_int_list(config.get("BATCH_STEPS")),
        "aggregate_episode_csv": str(aggregate_csv),
        "summary_csv": str(summary_csv),
        "evaluated": found,
        "reused_from_earlier_job": [
            {"restore_run": run["restore_run"], "checkpoint_step": run["checkpoint_step"]}
            for run in reused
        ],
        "missing_checkpoints": [
            {"restore_run": run["restore_run"], "checkpoint_step": run["checkpoint_step"]}
            for run in missing
        ],
    }
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return path


def _tagged(filename: str, tag: str) -> str:
    """``name.csv`` + ``seed42`` -> ``name_seed42.csv``; no tag, no change."""
    if not tag:
        return filename
    stem, dot, suffix = filename.rpartition(".")
    if not dot:
        return f"{filename}_{tag}"
    return f"{stem}_{tag}.{suffix}"


@hydra.main(
    version_base="1.3",
    config_path="../../../config/rl_configs",
    config_name="eval_stop_quoting",
)
def main(cfg) -> None:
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

    checkpoint_root_value = str(config.get("CHECKPOINT_ROOT") or "").strip()
    if checkpoint_root_value:
        checkpoint_root = Path(checkpoint_root_value)
    else:
        world_config = _read_env_world_config(env_config_path)
        checkpoint_root = (
            Path(world_config.get("alphatradePath", repo_root)) / "checkpoints" / "MARLCheckpoints"
        )
    restore_project = str(config["RESTORE_PROJECT"])

    steps = parse_int_list(config.get("BATCH_STEPS"))
    only_runs = parse_name_list(config.get("BATCH_RUNS"))
    only_seeds = parse_int_list(config.get("BATCH_SEEDS"))
    combos = requested_combos(config.get("EVAL_COMBOS"))
    skip_existing = _as_bool(config.get("BATCH_SKIP_EXISTING", True))

    found, missing = discover_checkpoints(
        checkpoint_root / restore_project,
        steps,
        only_runs=only_runs,
        only_seeds=only_seeds,
        restore_project=restore_project,
    )

    print("[stop-quoting eval] eval timePeriod:", eval_period)
    print("[stop-quoting eval] env config:", config["ENV_CONFIG"])
    print("[stop-quoting eval] combos:", combos, "eval seed:", config["SEED"])
    print(f"[stop-quoting eval] {len(found)} checkpoints found, {len(missing)} missing")
    for run in found:
        print(
            "  "
            f"{run['restore_run']}: step={run['checkpoint_step']} "
            f"rho_mm={run['rho_mm']!r} dir={run['checkpoint_dir']}"
        )
    for run in missing:
        print(f"  MISSING {run['restore_run']}: step={run['checkpoint_step']}")

    if _as_bool(config.get("BATCH_DRY_RUN", False)):
        print("[stop-quoting eval] dry run requested; no evaluations will be launched.")
        return
    if not found:
        raise FileNotFoundError(
            f"None of the requested checkpoints exist under {checkpoint_root / restore_project}."
        )

    all_rows: List[Dict[str, Any]] = []
    summary_lines: List[Dict[str, Any]] = []
    reused: List[Dict[str, Any]] = []
    for run in found:
        run_output_dir = per_checkpoint_dir / run["restore_run"]
        run_output_dir.mkdir(parents=True, exist_ok=True)
        step = int(run["checkpoint_step"])

        summary = (
            existing_summary(run_output_dir, step, combos, expected_settings(config, run))
            if skip_existing
            else None
        )
        if summary is not None:
            reused.append(run)
            print(
                f"[stop-quoting eval] {run['restore_run']} step {step}: "
                "already evaluated here, reading the existing files"
            )
        else:
            cmd = _single_eval_command(config, repo_root, run, run_output_dir)
            print("[stop-quoting eval] running:", " ".join(cmd))
            subprocess.run(cmd, cwd=repo_root, check=True)
            summary = _load_summary(run_output_dir, step)

        rows = _read_episode_rows(summary, run)
        for row in rows:
            row["rho_label"] = run["rho_label"]
            row["rho_multiple"] = str(run["rho_multiple"])
            row["train_seed"] = str(run["seed"])
        all_rows.extend(rows)
        summary_lines.extend(summary_rows(rows, run, eval_period))

    tag = str(config.get("BATCH_TAG") or "").strip()
    aggregate_name = _tagged(
        str(config.get("AGGREGATE_EPISODE_CSV") or "stop_quoting_episode_metrics.csv"), tag
    )
    summary_name = _tagged(
        str(config.get("SUMMARY_CSV") or "stop_quoting_eval_summary.csv"), tag
    )
    aggregate_csv = _write_aggregate_csv(output_dir, aggregate_name, all_rows)
    summary_csv = write_summary_csv(output_dir / summary_name, summary_lines)
    manifest_path = _write_manifest(
        output_dir,
        found,
        missing,
        reused,
        aggregate_csv,
        summary_csv,
        config,
        _tagged("stop_quoting_eval_manifest.json", tag),
    )

    print("[stop-quoting eval] wrote", aggregate_csv)
    print("[stop-quoting eval] wrote", summary_csv)
    print("[stop-quoting eval] wrote", manifest_path)
    print("[stop-quoting eval] episode rows:", len(all_rows))
    if missing:
        print(
            f"[stop-quoting eval] WARNING: {len(missing)} requested checkpoints were not on disk; "
            "they are listed in the manifest."
        )


if __name__ == "__main__":
    main()
