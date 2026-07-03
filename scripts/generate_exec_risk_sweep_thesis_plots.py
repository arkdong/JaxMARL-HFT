#!/usr/bin/env python3
"""
Generate thesis-ready plots for the execution-risk rho sweep.

Default inputs:
    runs/exec_risk_sweep_all_test_24335903/results/exec_risk_sweep_all_test/
        exec_risk_sweep_all_test_episode_metrics.csv
        exec_risk_sweep_all_manifest.json
        exec_risk_sweep_ll_remaining_trajectory.csv  # optional until exported

Outputs:
    results/EX_risk_sweep/thesis_plots/
        01_exec_risk_return_frontier.png/pdf
        02_rhoex_vs_remaining_risk.png/pdf
        03_rhoex_vs_slippage.png/pdf
        04_remaining_quantity_trajectory.png/pdf
        05_action_distribution_by_rho.png/pdf
        06_completion_terminal_penalty.png/pdf
        exec_risk_sweep_summary.csv
        action_distribution_summary.csv
        plot_manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "jaxmarl_hft_matplotlib"),
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


DEFAULT_INPUT_DIR = Path(
    "runs/exec_risk_sweep_all_test_24335903/results/exec_risk_sweep_all_test"
)
DEFAULT_OUT_DIR = Path("results/EX_risk_sweep/thesis_plots")

RHO_MULTIPLIERS = {
    "rho0": 0.0,
    "rho0p25": 0.25,
    "rho0p5": 0.5,
    "rho0p75": 0.75,
    "rho1": 1.0,
    "rho2": 2.0,
    "rho4": 4.0,
}
RHO_ORDER = tuple(RHO_MULTIPLIERS.keys())
RHO_TICK_LABELS = {
    "rho0": "0",
    "rho0p25": "0.25",
    "rho0p5": "0.5",
    "rho0p75": "0.75",
    "rho1": "1",
    "rho2": "2",
    "rho4": "4",
}
CORE_RHO_LABELS = frozenset(("rho0", "rho0p25", "rho1", "rho4"))

REQUIRED_EPISODE_COLUMNS = (
    "restore_run",
    "rho_ex",
    "checkpoint_step",
    "combo",
    "env_index",
    "sum_reward_base_ex",
    "sum_risk_penalty_ex",
    "sum_reward_ex",
    "sum_slippage",
    "mean_slippage",
    "std_slippage",
    "sum_squared_remaining_qty",
    "mean_squared_remaining_qty",
    "final_quant_left_before_terminal",
    "terminal_doom_quant",
    "completion_step",
    "completion_rate",
    "no_trade_rate_ex",
    "far_touch_rate",
    "mid_rate",
    "near_touch_rate",
    "passive_price_rate",
    "large_order_rate_5x",
    "medium_order_rate_2x",
)

TRAJECTORY_COLUMNS = (
    "rho_label",
    "rho_ex",
    "step",
    "mean_quant_left_before_terminal",
    "q25",
    "q75",
    "ci95_low",
    "ci95_high",
)

SUMMARY_METRICS = (
    "mean_squared_remaining_qty",
    "sum_squared_remaining_qty",
    "sum_slippage",
    "mean_slippage",
    "sum_reward_base_ex",
    "sum_risk_penalty_ex",
    "sum_reward_ex",
    "final_quant_left_before_terminal",
    "terminal_doom_quant",
    "completion_step",
    "completion_rate",
)

PRICE_BUCKET_COLUMNS = (
    ("no_trade", "no_trade_rate_ex"),
    ("far_touch", "far_touch_rate"),
    ("mid", "mid_rate"),
    ("near_touch", "near_touch_rate"),
    ("passive_price", "passive_price_rate"),
)

COLORS = {
    "blue": "#2563EB",
    "cyan": "#0891B2",
    "orange": "#D97706",
    "purple": "#9333EA",
    "green": "#059669",
    "red": "#DC2626",
    "slate": "#0F172A",
    "muted": "#475569",
    "gray": "#64748B",
    "light_gray": "#CBD5E1",
    "very_light_gray": "#F1F5F9",
    "grid": "#E2E8F0",
    "spine": "#334155",
}

RHO_COLORS = {
    "rho0": COLORS["gray"],
    "rho0p25": COLORS["blue"],
    "rho0p5": COLORS["cyan"],
    "rho0p75": COLORS["green"],
    "rho1": COLORS["orange"],
    "rho2": "#E11D48",
    "rho4": COLORS["purple"],
}

PRICE_BUCKET_COLORS = {
    "no_trade": COLORS["light_gray"],
    "far_touch": COLORS["orange"],
    "mid": COLORS["cyan"],
    "near_touch": COLORS["blue"],
    "passive_price": COLORS["purple"],
}

MULTIPLIER_COLORS = {
    "no_trade": COLORS["light_gray"],
    "1x": COLORS["green"],
    "2x": COLORS["orange"],
    "5x": COLORS["purple"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate thesis-ready execution-risk rho sweep figures.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing the aggregate episode CSV and manifest.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for generated figures and summaries.",
    )
    parser.add_argument(
        "--combo",
        default="LL",
        help="Evaluation combo to plot. Default: LL, learned MM vs learned Execution.",
    )
    parser.add_argument(
        "--expected-episodes",
        type=int,
        default=4096,
        help="Expected episode count per rho label for the selected combo.",
    )
    parser.add_argument(
        "--expected-steps",
        type=int,
        default=64,
        help="Expected step count for the remaining-quantity trajectory CSV.",
    )
    parser.add_argument(
        "--trajectory-csv",
        type=Path,
        default=None,
        help=(
            "Optional trajectory CSV path. Defaults to "
            "<input-dir>/exec_risk_sweep_ll_remaining_trajectory.csv."
        ),
    )
    parser.add_argument(
        "--require-trajectory",
        action="store_true",
        help="Fail if the trajectory CSV needed for Figure 4 is missing.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        help="Figure formats to write.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI.")
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (6.8, 4.2),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.8,
            "axes.titleweight": "semibold",
            "axes.labelcolor": COLORS["slate"],
            "axes.edgecolor": COLORS["spine"],
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": COLORS["slate"],
            "ytick.color": COLORS["slate"],
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.7,
            "legend.frameon": False,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def rho_display_label(label: str) -> str:
    return RHO_TICK_LABELS.get(label, label)


def rho_tick_labels() -> list[str]:
    return [rho_display_label(label) for label in RHO_ORDER]


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required file is empty: {path}")


def read_csv_required(path: Path) -> pd.DataFrame:
    require_file(path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV has no rows: {path}")
    ensure_unique_columns(df, source=path)
    return df


def read_json_required(path: Path) -> dict:
    require_file(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_unique_columns(df: pd.DataFrame, *, source: Path | str) -> None:
    duplicates = df.columns[df.columns.duplicated()].tolist()
    if duplicates:
        raise ValueError(f"{source} has duplicate columns: {duplicates}")


def coerce_numeric(df: pd.DataFrame, skip: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    skip_set = set(skip)
    for col in out.columns:
        if col in skip_set:
            continue
        try:
            out[col] = pd.to_numeric(out[col])
        except (TypeError, ValueError):
            pass
    return out


def validate_columns(df: pd.DataFrame, required: Sequence[str], *, source: Path | str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def ci95(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) <= 1:
        return 0.0
    return float(1.96 * values.std(ddof=1) / math.sqrt(len(values)))


def first_unique(series: pd.Series, *, label: str, column: str) -> float | int | str:
    values = series.dropna().unique()
    if len(values) != 1:
        raise ValueError(f"Expected one {column} value for {label}, got {values!r}")
    value = values[0]
    if isinstance(value, np.generic):
        return value.item()
    return value


def resolve_input_files(input_dir: Path) -> tuple[Path, Path, dict]:
    manifest_path = input_dir / "exec_risk_sweep_all_manifest.json"
    manifest = read_json_required(manifest_path)
    episode_from_manifest = manifest.get("aggregate_episode_csv")

    candidates: list[Path] = []
    if episode_from_manifest:
        manifest_csv = Path(str(episode_from_manifest))
        candidates.append(manifest_csv)
        candidates.append(input_dir / manifest_csv.name)
    candidates.append(input_dir / "exec_risk_sweep_all_test_episode_metrics.csv")
    candidates.append(input_dir / "exec_risk_sweep_all_episode_metrics.csv")

    for path in candidates:
        if path.exists():
            return path, manifest_path, manifest
    raise FileNotFoundError(
        "Could not locate aggregate execution-risk episode CSV. Tried: "
        + ", ".join(str(path) for path in candidates)
    )


def validate_test_input_source(
    episode_csv: Path,
    aggregate_manifest: Path,
    manifest: dict,
) -> None:
    time_period = str(manifest.get("time_period", "")).lower()
    if time_period != "test":
        raise ValueError(
            f"Expected aggregate manifest time_period='test' in {aggregate_manifest}, "
            f"got {manifest.get('time_period')!r}"
        )

    purpose = str(manifest.get("purpose", ""))
    if purpose != "exec_risk_sweep_all_latest_checkpoint_eval":
        raise ValueError(
            "Expected execution-risk sweep aggregate manifest, "
            f"got purpose={purpose!r}"
        )

    env_config = str(manifest.get("env_config", ""))
    if not env_config.endswith("2_player_mm_risk_sweep_test.json"):
        raise ValueError(
            "Expected test environment config "
            f"2_player_mm_risk_sweep_test.json, got {env_config!r}"
        )

    aggregate_episode_csv = manifest.get("aggregate_episode_csv")
    if aggregate_episode_csv and Path(str(aggregate_episode_csv)).name != episode_csv.name:
        raise ValueError(
            "Aggregate manifest points at a different episode CSV: "
            f"{aggregate_episode_csv!r} != {episode_csv.name!r}"
        )


def validate_rho_order(labels: Sequence[str]) -> None:
    unknown = [label for label in labels if label not in RHO_MULTIPLIERS]
    if unknown:
        raise ValueError(f"Unknown rho labels: {unknown}. Known labels: {list(RHO_ORDER)}")


def prepare_episode_metrics(
    episode_csv: Path,
    *,
    combo: str,
    expected_episodes: int,
) -> pd.DataFrame:
    metrics = read_csv_required(episode_csv)
    validate_columns(metrics, REQUIRED_EPISODE_COLUMNS, source=episode_csv)

    metrics = coerce_numeric(
        metrics,
        skip=(
            "restore_project",
            "restore_run",
            "combo",
            "source_summary_json",
            "source_episode_csv",
        ),
    )
    metrics["rho_label"] = metrics["restore_run"].astype(str)
    validate_rho_order(metrics["rho_label"].dropna().unique().tolist())

    combo = combo.upper()
    metrics = metrics[
        (metrics["combo"].astype(str).str.upper() == combo)
        & metrics["rho_label"].isin(RHO_ORDER)
    ].copy()
    if metrics.empty:
        raise ValueError(f"No rows found for combo={combo!r} and rho labels {list(RHO_ORDER)}")

    found = set(metrics["rho_label"].unique())
    missing = [label for label in RHO_ORDER if label not in found]
    if missing:
        raise ValueError(f"Missing rho labels for combo={combo!r}: {missing}")

    counts = metrics.groupby("rho_label").size()
    bad_counts = counts[counts != expected_episodes]
    if not bad_counts.empty:
        raise ValueError(
            f"Expected {expected_episodes} episodes per rho for combo={combo!r}, "
            f"but got {bad_counts.to_dict()}"
        )

    metrics["rho_multiplier"] = metrics["rho_label"].map(RHO_MULTIPLIERS).astype(float)
    order = {label: idx for idx, label in enumerate(RHO_ORDER)}
    metrics["rho_order"] = metrics["rho_label"].map(order).astype(int)
    metrics = metrics.sort_values(["rho_order", "env_index"]).reset_index(drop=True)
    return metrics


def build_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in RHO_ORDER:
        part = metrics[metrics["rho_label"] == label]
        row = {
            "rho_label": label,
            "rho_position": RHO_ORDER.index(label),
            "rho_multiplier": RHO_MULTIPLIERS[label],
            "rho_ex": float(first_unique(part["rho_ex"], label=label, column="rho_ex")),
            "checkpoint_step": int(
                first_unique(part["checkpoint_step"], label=label, column="checkpoint_step")
            ),
            "episodes": int(len(part)),
        }
        for metric in SUMMARY_METRICS:
            values = pd.to_numeric(part[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
            row[f"{metric}_ci95"] = ci95(values)
            row[f"{metric}_median"] = float(values.median())
            row[f"{metric}_p25"] = float(values.quantile(0.25))
            row[f"{metric}_p75"] = float(values.quantile(0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def action_distribution_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in RHO_ORDER:
        part = metrics[metrics["rho_label"] == label]
        row = {
            "rho_label": label,
            "rho_position": RHO_ORDER.index(label),
            "rho_multiplier": RHO_MULTIPLIERS[label],
            "rho_ex": float(first_unique(part["rho_ex"], label=label, column="rho_ex")),
            "episodes": int(len(part)),
        }

        for out_name, col in PRICE_BUCKET_COLUMNS:
            values = pd.to_numeric(part[col], errors="coerce")
            if values.dropna().empty:
                raise ValueError(f"{col} is empty for {label}; expected learned execution actions.")
            row[out_name] = float(values.mean())

        no_trade = float(row["no_trade"])
        medium = float(pd.to_numeric(part["medium_order_rate_2x"], errors="coerce").mean())
        large = float(pd.to_numeric(part["large_order_rate_5x"], errors="coerce").mean())
        one_x = 1.0 - no_trade - medium - large
        if one_x < 0 and abs(one_x) < 1e-9:
            one_x = 0.0
        if one_x < -1e-6:
            raise ValueError(
                f"Reconstructed 1x action rate for {label} is negative: {one_x}"
            )

        row["price_bucket_sum"] = float(
            row["no_trade"]
            + row["far_touch"]
            + row["mid"]
            + row["near_touch"]
            + row["passive_price"]
        )
        row["multiplier_no_trade"] = no_trade
        row["multiplier_1x"] = float(max(one_x, 0.0))
        row["multiplier_2x"] = medium
        row["multiplier_5x"] = large
        row["multiplier_bucket_sum"] = float(
            row["multiplier_no_trade"]
            + row["multiplier_1x"]
            + row["multiplier_2x"]
            + row["multiplier_5x"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def load_trajectory(
    trajectory_csv: Path,
    *,
    expected_steps: int,
    require: bool,
) -> pd.DataFrame | None:
    if not trajectory_csv.exists():
        if require:
            raise FileNotFoundError(
                f"Figure 4 requires trajectory CSV, but it was not found: {trajectory_csv}"
            )
        return None

    trajectory = read_csv_required(trajectory_csv)
    validate_columns(trajectory, TRAJECTORY_COLUMNS, source=trajectory_csv)
    trajectory = coerce_numeric(trajectory, skip=("rho_label",))
    trajectory["rho_label"] = trajectory["rho_label"].astype(str)
    validate_rho_order(trajectory["rho_label"].dropna().unique().tolist())

    found = set(trajectory["rho_label"].unique())
    missing = [label for label in RHO_ORDER if label not in found]
    if missing:
        raise ValueError(f"Trajectory CSV is missing rho labels: {missing}")

    expected_rows = len(RHO_ORDER) * expected_steps
    if len(trajectory) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} trajectory rows "
            f"({len(RHO_ORDER)} rho labels * {expected_steps} steps), got {len(trajectory)}"
        )

    for label in RHO_ORDER:
        steps = sorted(
            int(step) for step in trajectory.loc[trajectory["rho_label"] == label, "step"]
        )
        expected = list(range(expected_steps))
        if steps != expected:
            raise ValueError(f"Trajectory steps for {label} do not equal {expected}")

    order = {label: idx for idx, label in enumerate(RHO_ORDER)}
    trajectory["rho_order"] = trajectory["rho_label"].map(order).astype(int)
    return trajectory.sort_values(["rho_order", "step"]).reset_index(drop=True)


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    written = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        written.append(str(path))
    plt.close(fig)
    return written


def setup_axis(ax: plt.Axes, *, x_grid: bool = False) -> None:
    ax.grid(True, axis="both" if x_grid else "y")
    ax.set_axisbelow(True)
    ax.margins(x=0.03)
    ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.85)


def set_rho_ticks(ax: plt.Axes) -> None:
    ax.set_xticks(np.arange(len(RHO_ORDER)))
    ax.set_xticklabels(rho_tick_labels())


def plot_exec_risk_return_frontier(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.0, 4.35))
    x = summary["mean_squared_remaining_qty_mean"].to_numpy(dtype=float)
    y = summary["sum_slippage_mean"].to_numpy(dtype=float)
    xerr = summary["mean_squared_remaining_qty_ci95"].to_numpy(dtype=float)
    yerr = summary["sum_slippage_ci95"].to_numpy(dtype=float)

    ax.plot(x, y, color=COLORS["light_gray"], linewidth=1.4, zorder=1)
    ax.errorbar(
        x,
        y,
        xerr=xerr,
        yerr=yerr,
        fmt="none",
        ecolor=COLORS["gray"],
        elinewidth=0.9,
        capsize=2.5,
        alpha=0.65,
        zorder=2,
    )

    for _, row in summary.iterrows():
        label = str(row["rho_label"])
        core = label in CORE_RHO_LABELS
        ax.scatter(
            row["mean_squared_remaining_qty_mean"],
            row["sum_slippage_mean"],
            s=78 if core else 42,
            color=RHO_COLORS[label],
            edgecolor="white",
            linewidth=0.9,
            zorder=4 if core else 3,
        )
        if core:
            ax.annotate(
                rho_display_label(label),
                xy=(row["mean_squared_remaining_qty_mean"], row["sum_slippage_mean"]),
                xytext=(7, 5),
                textcoords="offset points",
                fontsize=8.6,
                color=COLORS["slate"],
                weight="semibold",
            )

    ax.set_title("Execution risk-return frontier")
    ax.set_xlabel("Mean squared remaining quantity")
    ax.set_ylabel("Mean summed slippage")
    setup_axis(ax, x_grid=True)
    fig.tight_layout()
    return save_figure(fig, out_dir, "01_exec_risk_return_frontier", formats, dpi)


def plot_rhoex_vs_remaining_risk(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = summary["rho_position"].to_numpy(dtype=float)
    y = summary["mean_squared_remaining_qty_mean"].to_numpy(dtype=float)
    ci = summary["mean_squared_remaining_qty_ci95"].to_numpy(dtype=float)

    ax.fill_between(x, y - ci, y + ci, color=COLORS["blue"], alpha=0.13, linewidth=0)
    ax.plot(
        x,
        y,
        marker="o",
        color=COLORS["blue"],
        markerfacecolor="white",
        markeredgewidth=1.7,
        markersize=5.8,
        linewidth=2.0,
    )
    ax.set_title("$\\rho_{EX}$ reduces remaining-position risk")
    ax.set_xlabel("$\\rho_{EX}$ multiplier")
    ax.set_ylabel("Mean per-step squared remaining quantity")
    ax.set_ylim(bottom=0)
    set_rho_ticks(ax)
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, "02_rhoex_vs_remaining_risk", formats, dpi)


def plot_rhoex_vs_slippage(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = summary["rho_position"].to_numpy(dtype=float)
    y = summary["sum_slippage_mean"].to_numpy(dtype=float)
    ci = summary["sum_slippage_ci95"].to_numpy(dtype=float)

    ax.fill_between(x, y - ci, y + ci, color=COLORS["orange"], alpha=0.14, linewidth=0)
    ax.plot(
        x,
        y,
        marker="o",
        color=COLORS["orange"],
        markerfacecolor="white",
        markeredgewidth=1.7,
        markersize=5.8,
        linewidth=2.0,
    )
    ax.axhline(0.0, color=COLORS["light_gray"], linewidth=0.9, zorder=0)
    ax.set_title("$\\rho_{EX}$ versus execution cost")
    ax.set_xlabel("$\\rho_{EX}$ multiplier")
    ax.set_ylabel("Mean summed slippage")
    set_rho_ticks(ax)
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, "03_rhoex_vs_slippage", formats, dpi)


def plot_remaining_quantity_trajectory(
    trajectory: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.0, 4.35))

    for label in RHO_ORDER:
        part = trajectory[trajectory["rho_label"] == label]
        color = RHO_COLORS[label]
        core = label in CORE_RHO_LABELS
        x = part["step"].to_numpy(dtype=float)
        mean = part["mean_quant_left_before_terminal"].to_numpy(dtype=float)
        q25 = part["q25"].to_numpy(dtype=float)
        q75 = part["q75"].to_numpy(dtype=float)
        ax.fill_between(
            x,
            q25,
            q75,
            color=color,
            alpha=0.12 if core else 0.06,
            linewidth=0,
        )
        ax.plot(
            x,
            mean,
            color=color,
            linewidth=2.15 if core else 1.25,
            alpha=0.95 if core else 0.55,
            label=rho_display_label(label),
        )

    ax.set_title("Remaining quantity trajectory")
    ax.set_xlabel("Step")
    ax.set_ylabel("Mean remaining quantity $X_t$")
    ax.set_xlim(left=0, right=float(trajectory["step"].max()))
    ax.set_ylim(bottom=0)
    setup_axis(ax, x_grid=True)
    ax.legend(
        title="$\\rho_{EX}$",
        ncol=4,
        loc="upper right",
        columnspacing=1.0,
        handlelength=1.7,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "04_remaining_quantity_trajectory", formats, dpi)


def plot_action_distribution_by_rho(
    actions: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), sharey=True)
    x = actions["rho_position"].to_numpy(dtype=float)
    width = 0.72

    price_buckets = (
        ("no_trade", "No trade"),
        ("far_touch", "Far-touch"),
        ("mid", "Mid"),
        ("near_touch", "Near-touch"),
        ("passive_price", "Passive"),
    )
    bottom = np.zeros(len(actions), dtype=float)
    for key, label in price_buckets:
        values = actions[key].to_numpy(dtype=float)
        axes[0].bar(
            x,
            values,
            width=width,
            bottom=bottom,
            color=PRICE_BUCKET_COLORS[key],
            edgecolor="white",
            linewidth=0.45,
            label=label,
        )
        bottom += values

    multiplier_buckets = (
        ("multiplier_no_trade", "No trade", "no_trade"),
        ("multiplier_1x", "1x", "1x"),
        ("multiplier_2x", "2x", "2x"),
        ("multiplier_5x", "5x", "5x"),
    )
    bottom = np.zeros(len(actions), dtype=float)
    for col, label, color_key in multiplier_buckets:
        values = actions[col].to_numpy(dtype=float)
        axes[1].bar(
            x,
            values,
            width=width,
            bottom=bottom,
            color=MULTIPLIER_COLORS[color_key],
            edgecolor="white",
            linewidth=0.45,
            label=label,
        )
        bottom += values

    axes[0].set_title("Price bucket mix")
    axes[1].set_title("Quantity multiplier mix")
    for ax in axes:
        ax.set_xlabel("$\\rho_{EX}$ multiplier")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        set_rho_ticks(ax)
        setup_axis(ax)
    axes[0].set_ylabel("Share of execution actions")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save_figure(fig, out_dir, "05_action_distribution_by_rho", formats, dpi)


def plot_completion_terminal_penalty(
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    x = summary["rho_position"].to_numpy(dtype=float)
    width = 0.36

    axes[0].bar(
        x - width / 2,
        summary["final_quant_left_before_terminal_mean"],
        width=width,
        yerr=summary["final_quant_left_before_terminal_ci95"],
        color=COLORS["cyan"],
        edgecolor="white",
        linewidth=0.6,
        capsize=2.5,
        label="Final unfinished qty",
    )
    axes[0].bar(
        x + width / 2,
        summary["terminal_doom_quant_mean"],
        width=width,
        yerr=summary["terminal_doom_quant_ci95"],
        color=COLORS["purple"],
        edgecolor="white",
        linewidth=0.6,
        capsize=2.5,
        label="Terminal doom qty",
    )
    axes[0].set_title("Terminal unfinished quantity")
    axes[0].set_xlabel("$\\rho_{EX}$ multiplier")
    axes[0].set_ylabel("Mean quantity")
    axes[0].set_ylim(bottom=0)
    set_rho_ticks(axes[0])
    setup_axis(axes[0])
    axes[0].legend(loc="upper right")

    completion_data = [
        pd.to_numeric(
            metrics.loc[metrics["rho_label"] == label, "completion_step"],
            errors="coerce",
        )
        .dropna()
        .to_numpy(dtype=float)
        for label in RHO_ORDER
    ]
    violin = axes[1].violinplot(
        completion_data,
        positions=np.arange(len(RHO_ORDER)),
        widths=0.72,
        showmeans=False,
        showextrema=False,
        showmedians=False,
    )
    for body, label in zip(violin["bodies"], RHO_ORDER):
        body.set_facecolor(RHO_COLORS[label])
        body.set_edgecolor("none")
        body.set_alpha(0.20 if label in CORE_RHO_LABELS else 0.13)

    axes[1].boxplot(
        completion_data,
        positions=np.arange(len(RHO_ORDER)),
        widths=0.22,
        showfliers=False,
        patch_artist=True,
        boxprops={
            "facecolor": "white",
            "edgecolor": COLORS["spine"],
            "linewidth": 0.85,
        },
        medianprops={"color": COLORS["orange"], "linewidth": 1.15},
        whiskerprops={"color": COLORS["spine"], "linewidth": 0.75},
        capprops={"color": COLORS["spine"], "linewidth": 0.75},
    )
    y_top = max(float(np.nanmax(data)) for data in completion_data if len(data))
    for _, row in summary.iterrows():
        axes[1].text(
            row["rho_position"],
            y_top + 1.2,
            f"{row['completion_rate_mean'] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=COLORS["muted"],
        )
    axes[1].set_title("Completion step distribution")
    axes[1].set_xlabel("$\\rho_{EX}$ multiplier")
    axes[1].set_ylabel("Completion step")
    axes[1].set_ylim(bottom=0, top=y_top + 5.0)
    set_rho_ticks(axes[1])
    setup_axis(axes[1])

    fig.tight_layout()
    return save_figure(fig, out_dir, "06_completion_terminal_penalty", formats, dpi)


def write_plot_manifest(
    out_dir: Path,
    *,
    input_dir: Path,
    episode_csv: Path,
    aggregate_manifest: Path,
    trajectory_csv: Path,
    trajectory_status: str,
    combo: str,
    expected_episodes: int,
    expected_steps: int,
    generated_files: list[str],
    summary_csv: Path,
    action_summary_csv: Path,
    skipped_figures: list[str],
) -> Path:
    path = out_dir / "plot_manifest.json"
    payload = {
        "schema_version": 1,
        "purpose": "exec_risk_sweep_thesis_plots",
        "input_dir": str(input_dir),
        "episode_csv": str(episode_csv),
        "aggregate_manifest": str(aggregate_manifest),
        "trajectory_csv": str(trajectory_csv),
        "trajectory_status": trajectory_status,
        "combo": combo,
        "rho_order": list(RHO_ORDER),
        "core_rho_labels": sorted(CORE_RHO_LABELS, key=RHO_ORDER.index),
        "expected_episodes_per_rho": expected_episodes,
        "expected_trajectory_steps": expected_steps,
        "summary_csv": str(summary_csv),
        "action_distribution_summary_csv": str(action_summary_csv),
        "generated_files": generated_files,
        "skipped_figures": skipped_figures,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return path


def main() -> None:
    args = parse_args()
    configure_style()

    input_dir = args.input_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    episode_csv, aggregate_manifest, manifest = resolve_input_files(input_dir)
    validate_test_input_source(episode_csv, aggregate_manifest, manifest)

    metrics = prepare_episode_metrics(
        episode_csv,
        combo=args.combo,
        expected_episodes=args.expected_episodes,
    )
    summary = build_summary(metrics)
    actions = action_distribution_summary(metrics)

    summary_csv = out_dir / "exec_risk_sweep_summary.csv"
    action_summary_csv = out_dir / "action_distribution_summary.csv"
    summary.to_csv(summary_csv, index=False)
    actions.to_csv(action_summary_csv, index=False)

    trajectory_csv = (
        args.trajectory_csv
        if args.trajectory_csv is not None
        else input_dir / "exec_risk_sweep_ll_remaining_trajectory.csv"
    )
    trajectory = load_trajectory(
        trajectory_csv,
        expected_steps=args.expected_steps,
        require=args.require_trajectory,
    )

    generated_files: list[str] = [str(summary_csv), str(action_summary_csv)]
    skipped_figures: list[str] = []
    generated_files.extend(
        plot_exec_risk_return_frontier(summary, out_dir, args.formats, args.dpi)
    )
    generated_files.extend(
        plot_rhoex_vs_remaining_risk(summary, out_dir, args.formats, args.dpi)
    )
    generated_files.extend(plot_rhoex_vs_slippage(summary, out_dir, args.formats, args.dpi))
    if trajectory is not None:
        generated_files.extend(
            plot_remaining_quantity_trajectory(trajectory, out_dir, args.formats, args.dpi)
        )
        trajectory_status = "present"
    else:
        skipped_figures.append("04_remaining_quantity_trajectory")
        trajectory_status = "missing"
    generated_files.extend(
        plot_action_distribution_by_rho(actions, out_dir, args.formats, args.dpi)
    )
    generated_files.extend(
        plot_completion_terminal_penalty(metrics, summary, out_dir, args.formats, args.dpi)
    )

    manifest_path = write_plot_manifest(
        out_dir,
        input_dir=input_dir,
        episode_csv=episode_csv,
        aggregate_manifest=aggregate_manifest,
        trajectory_csv=trajectory_csv,
        trajectory_status=trajectory_status,
        combo=args.combo.upper(),
        expected_episodes=args.expected_episodes,
        expected_steps=args.expected_steps,
        generated_files=generated_files,
        summary_csv=summary_csv,
        action_summary_csv=action_summary_csv,
        skipped_figures=skipped_figures,
    )
    print(f"[exec-risk thesis plots] wrote {summary_csv}")
    print(f"[exec-risk thesis plots] wrote {action_summary_csv}")
    print(f"[exec-risk thesis plots] wrote {manifest_path}")
    if skipped_figures:
        print(
            "[exec-risk thesis plots] skipped figures awaiting data:",
            ", ".join(skipped_figures),
        )
    print(f"[exec-risk thesis plots] figure files: {len(generated_files) - 2}")


if __name__ == "__main__":
    main()
