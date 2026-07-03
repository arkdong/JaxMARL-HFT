#!/usr/bin/env python3
"""
Generate thesis-ready plots for the learned MM rho-risk sweep.

Default inputs:
    runs/mm_risk_sweep_all_test_24327065/results/mm_risk_sweep_all_test/
        mm_risk_sweep_all_test_episode_metrics.csv
        mm_risk_sweep_all_manifest.json
        per_checkpoint/*/mm_risk_sweep_baseline_summary_step_*.json

Outputs:
    results/MM_risk_sweep/thesis_plots/
        01_rhomm_vs_mean_q2.png/pdf
        02_risk_return_frontier.png/pdf
        03_activity_collapse.png/pdf
        04_action_distribution_by_rho.png/pdf
        05_final_pv_distribution.png/pdf
        06_drawdown_vs_rho.png/pdf
        mm_risk_sweep_summary.csv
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
    "runs/mm_risk_sweep_all_test_24327065/results/mm_risk_sweep_all_test"
)
DEFAULT_OUT_DIR = Path("results/MM_risk_sweep/thesis_plots")

RHO_MULTIPLIERS = {
    "rho0": 0.0,
    "rho0p1": 0.1,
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
    "rho0p1": "0.1",
    "rho0p25": "0.25",
    "rho0p5": "0.5",
    "rho0p75": "0.75",
    "rho1": "1",
    "rho2": "2",
    "rho4": "4",
}

REQUIRED_EPISODE_COLUMNS = (
    "restore_run",
    "rho_mm",
    "checkpoint_step",
    "combo",
    "env_index",
    "mean_squared_inventory",
    "final_portfolio_value",
    "max_drawdown_portfolio_value",
    "no_trade_rate_mm",
    "order_submission_rate_mm",
    "mean_market_share",
    "source_summary_json",
    "source_episode_csv",
)

ACTION_BUCKETS = ("action_0", "actions_5_6", "action_9", "other_actions")

COLORS = {
    "blue": "#2563EB",
    "orange": "#D97706",
    "green": "#059669",
    "red": "#DC2626",
    "purple": "#C026D3",
    "sky": "#0891B2",
    "gray": "#64748B",
    "light_gray": "#CBD5E1",
    "very_light_gray": "#F1F5F9",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "spine": "#334155",
    "zero": "#94A3B8",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate thesis-ready MM rho-risk sweep figures.",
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
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        help="Figure formats to write.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI.")
    parser.add_argument(
        "--skip-story-checks",
        action="store_true",
        help="Skip strict checks against the final test-run headline values.",
    )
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
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": COLORS["spine"],
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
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
    return df


def read_json_required(path: Path) -> dict:
    require_file(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_test_input_source(
    input_dir: Path,
    episode_csv: Path,
    aggregate_manifest: Path,
    manifest: dict,
) -> None:
    input_dir_text = str(input_dir).lower()
    if "mm_risk_sweep_all_test" not in input_dir_text:
        raise ValueError(
            "Expected input-dir to point at mm_risk_sweep_all_test results, "
            f"got {input_dir}"
        )

    time_period = str(manifest.get("time_period", "")).lower()
    if time_period != "test":
        raise ValueError(
            f"Expected aggregate manifest time_period='test' in {aggregate_manifest}, "
            f"got {manifest.get('time_period')!r}"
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


def validate_episode_source_paths(
    metrics: pd.DataFrame,
    *,
    combo: str,
) -> None:
    source_columns = [
        col
        for col in ("source_summary_json", "source_episode_csv")
        if col in metrics.columns
    ]
    for col in source_columns:
        values = metrics[col].astype(str)
        missing_test_marker = values[
            ~values.str.contains("mm_risk_sweep_all_test", case=False, na=False)
        ]
        if not missing_test_marker.empty:
            example = missing_test_marker.iloc[0]
            raise ValueError(
                f"{col} contains a non-test source path, for example: {example}"
            )

        lower_values = values.str.lower()
        as_sources = values[
            lower_values.str.contains("/results/as", regex=False, na=False)
            | lower_values.str.contains("/as/", regex=False, na=False)
            | lower_values.str.contains("as_test_", regex=False, na=False)
        ]
        if not as_sources.empty:
            raise ValueError(
                f"{col} appears to reference AS-model data, for example: "
                f"{as_sources.iloc[0]}"
            )

    if "source_episode_csv" in metrics.columns:
        expected_combo_marker = f"_{combo}_episodes_"
        bad_combo_sources = metrics[
            ~metrics["source_episode_csv"]
            .astype(str)
            .str.contains(expected_combo_marker, case=False, regex=False, na=False)
        ]
        if not bad_combo_sources.empty:
            example = bad_combo_sources["source_episode_csv"].iloc[0]
            raise ValueError(
                f"Expected source_episode_csv paths for combo={combo!r}, "
                f"but found: {example}"
            )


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


def validate_columns(df: pd.DataFrame, required: Sequence[str], *, source: Path) -> None:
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
        skip=("restore_project", "restore_run", "inv_penalty", "combo", "source_summary_json", "source_episode_csv"),
    )
    metrics["rho_label"] = metrics["restore_run"].astype(str)
    metrics = metrics[(metrics["combo"].astype(str) == combo) & metrics["rho_label"].isin(RHO_ORDER)].copy()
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
        q2 = part["mean_squared_inventory"]
        pv = part["final_portfolio_value"]
        drawdown = part["max_drawdown_portfolio_value"]
        rows.append(
            {
                "rho_label": label,
                "rho_position": RHO_ORDER.index(label),
                "rho_multiplier": RHO_MULTIPLIERS[label],
                "rho_mm": float(first_unique(part["rho_mm"], label=label, column="rho_mm")),
                "checkpoint_step": int(first_unique(part["checkpoint_step"], label=label, column="checkpoint_step")),
                "episodes": int(len(part)),
                "mean_squared_inventory_mean": float(q2.mean()),
                "mean_squared_inventory_std": float(q2.std(ddof=1)),
                "mean_squared_inventory_ci95": ci95(q2),
                "final_portfolio_value_mean": float(pv.mean()),
                "final_portfolio_value_std": float(pv.std(ddof=1)),
                "final_portfolio_value_ci95": ci95(pv),
                "final_portfolio_value_median": float(pv.median()),
                "final_portfolio_value_p05": float(pv.quantile(0.05)),
                "final_portfolio_value_p95": float(pv.quantile(0.95)),
                "max_drawdown_portfolio_value_mean": float(drawdown.mean()),
                "max_drawdown_portfolio_value_std": float(drawdown.std(ddof=1)),
                "max_drawdown_portfolio_value_ci95": ci95(drawdown),
                "no_trade_rate_mm_mean": float(part["no_trade_rate_mm"].mean()),
                "order_submission_rate_mm_mean": float(part["order_submission_rate_mm"].mean()),
                "mean_market_share_mean": float(part["mean_market_share"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summary_json_for_label(metrics: pd.DataFrame, label: str) -> Path:
    part = metrics[metrics["rho_label"] == label]
    path = first_unique(part["source_summary_json"], label=label, column="source_summary_json")
    return Path(str(path))


def action_bucket_summary(metrics: pd.DataFrame, *, combo: str) -> pd.DataFrame:
    rows = []
    for label in RHO_ORDER:
        path = summary_json_for_label(metrics, label)
        payload = read_json_required(path)
        try:
            dist = payload["combo_results"][combo]["agent_metrics"]["MarketMaking"][
                "action_distribution_pct"
            ]
        except KeyError as exc:
            raise ValueError(f"Missing MarketMaking action distribution in {path}") from exc

        dist_float = {str(key): float(value) for key, value in dist.items()}
        action_0 = dist_float.get("0", 0.0)
        actions_5_6 = dist_float.get("5", 0.0) + dist_float.get("6", 0.0)
        action_9 = dist_float.get("9", 0.0)
        other_actions = sum(
            value
            for key, value in dist_float.items()
            if key not in {"0", "5", "6", "9"}
        )
        bucket_sum = action_0 + actions_5_6 + action_9 + other_actions
        if not np.isclose(bucket_sum, 100.0, atol=1e-6):
            raise ValueError(
                f"Action buckets for {label} sum to {bucket_sum:.12f}, expected 100.0"
            )
        rows.append(
            {
                "rho_label": label,
                "rho_position": RHO_ORDER.index(label),
                "rho_multiplier": RHO_MULTIPLIERS[label],
                "action_0": action_0,
                "actions_5_6": actions_5_6,
                "action_9": action_9,
                "other_actions": other_actions,
                "bucket_sum": bucket_sum,
                "source_summary_json": str(path),
            }
        )
    return pd.DataFrame(rows)


def validate_story_checks(summary: pd.DataFrame) -> dict[str, float | bool]:
    keyed = summary.set_index("rho_label")
    checks = {
        "rho0_mean_q2": float(keyed.loc["rho0", "mean_squared_inventory_mean"]),
        "rho0p25_mean_q2": float(keyed.loc["rho0p25", "mean_squared_inventory_mean"]),
        "rho0p5_mean_q2": float(keyed.loc["rho0p5", "mean_squared_inventory_mean"]),
        "rho4_mean_drawdown": float(keyed.loc["rho4", "max_drawdown_portfolio_value_mean"]),
        "rho0_mean_drawdown": float(keyed.loc["rho0", "max_drawdown_portfolio_value_mean"]),
    }
    expected = {
        "rho0_mean_q2": 279.90,
        "rho0p25_mean_q2": 146.63,
        "rho0_mean_drawdown": 389.10,
        "rho4_mean_drawdown": 2.13,
    }
    tolerances = {
        "rho0_mean_q2": 0.20,
        "rho0p25_mean_q2": 0.20,
        "rho0_mean_drawdown": 0.30,
        "rho4_mean_drawdown": 0.05,
    }
    for key, expected_value in expected.items():
        if abs(checks[key] - expected_value) > tolerances[key]:
            raise ValueError(
                f"Story check failed for {key}: got {checks[key]:.6f}, "
                f"expected about {expected_value:.6f}"
            )

    low_activity = keyed.loc[["rho0p5", "rho0p75", "rho1", "rho2", "rho4"], "mean_squared_inventory_mean"]
    if not bool((low_activity < 1.0).all()):
        raise ValueError(
            "Story check failed: expected rho0p5+ mean Q^2 values to be below 1.0, "
            f"got {low_activity.to_dict()}"
        )
    checks["rho0p5_plus_q2_below_1"] = True
    return checks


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


def setup_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.margins(x=0.03)
    ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.85)


def set_rho_ticks(ax: plt.Axes) -> None:
    ax.set_xticks(np.arange(len(RHO_ORDER)))
    ax.set_xticklabels(rho_tick_labels())


def shade_low_activity_regime(ax: plt.Axes) -> None:
    ax.axvspan(
        2.5,
        len(RHO_ORDER) - 0.5,
        color=COLORS["very_light_gray"],
        alpha=0.75,
        zorder=0,
    )


def plot_rhomm_vs_q2(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = summary["rho_position"].to_numpy(dtype=float)
    y = summary["mean_squared_inventory_mean"].to_numpy(dtype=float)
    ci = summary["mean_squared_inventory_ci95"].to_numpy(dtype=float)

    shade_low_activity_regime(ax)
    ax.fill_between(
        x,
        y - ci,
        y + ci,
        color=COLORS["blue"],
        alpha=0.12,
        linewidth=0,
        label="95% CI",
    )
    ax.plot(
        x,
        y,
        marker="o",
        color=COLORS["blue"],
        markerfacecolor="white",
        markeredgewidth=1.8,
        markersize=5.5,
        linewidth=2.0,
        label="Mean inventory exposure",
    )
    ax.axvline(2.5, linestyle="--", linewidth=0.95, color=COLORS["gray"], alpha=0.8)
    ax.annotate(
        "low-activity regime",
        xy=(3, summary.loc[summary["rho_label"] == "rho0p5", "mean_squared_inventory_mean"].iloc[0]),
        xytext=(4.15, summary["mean_squared_inventory_mean"].max() * 0.52),
        arrowprops={"arrowstyle": "->", "color": COLORS["muted"], "lw": 0.9},
        color=COLORS["muted"],
        fontsize=8.8,
    )
    ax.set_title("Inventory exposure falls as $\\rho_{MM}$ increases")
    ax.set_xlabel("$\\rho_{MM}$ multiplier")
    ax.set_ylabel("Mean $Q^2$")
    ax.set_ylim(bottom=-8, top=max(y) * 1.12)
    set_rho_ticks(ax)
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, "01_rhomm_vs_mean_q2", formats, dpi)


def plot_risk_return_frontier(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.0, 4.35))
    active = summary[summary["rho_multiplier"] <= 0.25]
    low_activity = summary[summary["rho_multiplier"] >= 0.5]

    ax.plot(
        summary["mean_squared_inventory_mean"],
        summary["final_portfolio_value_mean"],
        color=COLORS["light_gray"],
        linewidth=1.2,
        zorder=1,
    )
    ax.plot(
        active["mean_squared_inventory_mean"],
        active["final_portfolio_value_mean"],
        color=COLORS["blue"],
        linewidth=1.9,
        alpha=0.9,
        zorder=2,
    )
    ax.scatter(
        active["mean_squared_inventory_mean"],
        active["final_portfolio_value_mean"],
        s=54,
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.8,
        label="$\\rho_{MM}\\leq 0.25\\rho^*$",
        zorder=3,
    )
    ax.plot(
        low_activity["mean_squared_inventory_mean"],
        low_activity["final_portfolio_value_mean"],
        color=COLORS["orange"],
        linewidth=1.4,
        alpha=0.65,
        zorder=2,
    )
    ax.scatter(
        low_activity["mean_squared_inventory_mean"],
        low_activity["final_portfolio_value_mean"],
        s=46,
        marker="s",
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.8,
        label="$\\rho_{MM}\\geq 0.5\\rho^*$",
        zorder=3,
    )

    label_offsets = {
        "rho0": (-32, 6),
        "rho0p1": (6, -5),
        "rho0p25": (6, 7),
    }
    for _, row in active.iterrows():
        offset = label_offsets.get(str(row["rho_label"]), (6, 5))
        ax.annotate(
            rho_display_label(str(row["rho_label"])),
            (row["mean_squared_inventory_mean"], row["final_portfolio_value_mean"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            color=COLORS["text"],
        )

    inset = ax.inset_axes([0.08, 0.57, 0.36, 0.34])
    inset.plot(
        low_activity["mean_squared_inventory_mean"],
        low_activity["final_portfolio_value_mean"],
        color=COLORS["orange"],
        linewidth=1.0,
        alpha=0.75,
    )
    inset.scatter(
        low_activity["mean_squared_inventory_mean"],
        low_activity["final_portfolio_value_mean"],
        s=28,
        marker="s",
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    for _, row in low_activity.iterrows():
        inset.annotate(
            rho_display_label(str(row["rho_label"])),
            (row["mean_squared_inventory_mean"], row["final_portfolio_value_mean"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.0,
            color=COLORS["muted"],
        )
    inset.set_title("Zoom: $\\rho_{MM}\\geq0.5\\rho^*$", fontsize=7.6, pad=2.5)
    inset.set_xlim(0.15, 0.68)
    inset.set_ylim(-3.25, -0.65)
    inset.grid(True, axis="y", color=COLORS["grid"], linewidth=0.6, alpha=0.8)
    inset.tick_params(axis="both", labelsize=6.8, length=2.5, width=0.6)
    for spine in ("left", "bottom"):
        inset.spines[spine].set_color(COLORS["spine"])
        inset.spines[spine].set_linewidth(0.65)

    ax.axhline(0.0, linestyle=":", linewidth=0.95, color=COLORS["zero"], alpha=0.9)
    ax.set_title("Risk-return frontier")
    ax.set_xlabel("Mean $Q^2$")
    ax.set_ylabel("Mean final portfolio value")
    ax.set_xlim(left=-8, right=summary["mean_squared_inventory_mean"].max() * 1.06)
    ax.set_ylim(
        bottom=summary["final_portfolio_value_mean"].min() - 3.0,
        top=1.6,
    )
    setup_axis(ax)
    ax.legend(loc="lower left", handlelength=1.4)
    fig.tight_layout()
    return save_figure(fig, out_dir, "02_risk_return_frontier", formats, dpi)


def plot_activity_collapse(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    series = [
        ("no_trade_rate_mm_mean", "No-trade rate", COLORS["orange"], "o"),
        ("order_submission_rate_mm_mean", "Order submission rate", COLORS["blue"], "s"),
        ("mean_market_share_mean", "Market share", COLORS["green"], "^"),
    ]
    shade_low_activity_regime(ax)
    for col, label, color, marker in series:
        ax.plot(
            summary["rho_position"],
            summary[col],
            marker=marker,
            markerfacecolor="white",
            markeredgewidth=1.6,
            markersize=5.3,
            linewidth=1.9,
            color=color,
            label=label,
        )
    ax.axvline(2.5, linestyle="--", linewidth=0.95, color=COLORS["gray"], alpha=0.75)
    ax.set_ylim(-0.03, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_title("Trading activity collapses beyond $0.25\\rho^*$")
    ax.set_xlabel("$\\rho_{MM}$ multiplier")
    ax.set_ylabel("Rate / share")
    set_rho_ticks(ax)
    setup_axis(ax)
    ax.legend(loc="center right", handlelength=1.6)
    fig.tight_layout()
    return save_figure(fig, out_dir, "03_activity_collapse", formats, dpi)


def plot_action_distribution(
    actions: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.2, 4.55))
    x = np.arange(len(actions))
    bottom = np.zeros(len(actions))
    colors = {
        "action_0": COLORS["blue"],
        "actions_5_6": COLORS["green"],
        "action_9": COLORS["orange"],
        "other_actions": COLORS["light_gray"],
    }
    labels = {
        "action_0": "action 0",
        "actions_5_6": "actions 5+6",
        "action_9": "action 9",
        "other_actions": "other actions",
    }
    for col in ACTION_BUCKETS:
        values = actions[col].to_numpy(dtype=float)
        ax.bar(
            x,
            values,
            bottom=bottom,
            color=colors[col],
            edgecolor="white",
            linewidth=0.7,
            label=labels[col],
            width=0.68,
        )
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(rho_tick_labels(), rotation=0)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100.0))
    ax.set_title("MarketMaking action mix by $\\rho_{MM}$")
    ax.set_xlabel("$\\rho_{MM}$ multiplier")
    ax.set_ylabel("Action share")
    setup_axis(ax)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=4,
        handlelength=1.6,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.9))
    return save_figure(fig, out_dir, "04_action_distribution_by_rho", formats, dpi)


def plot_final_pv_distribution(
    metrics: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    data = [
        metrics.loc[metrics["rho_label"] == label, "final_portfolio_value"].to_numpy(dtype=float)
        for label in RHO_ORDER
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.35))
    box = ax.boxplot(
        data,
        tick_labels=rho_tick_labels(),
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": COLORS["text"], "linewidth": 1.3},
        meanprops={
            "marker": "D",
            "markerfacecolor": COLORS["orange"],
            "markeredgecolor": "white",
            "markersize": 4.5,
        },
        flierprops={
            "marker": ".",
            "markersize": 2,
            "markerfacecolor": COLORS["gray"],
            "markeredgecolor": COLORS["gray"],
            "alpha": 0.18,
        },
    )
    for patch in box["boxes"]:
        patch.set_facecolor("#DBEAFE")
        patch.set_edgecolor(COLORS["blue"])
        patch.set_linewidth(1.0)
    for whisker in box["whiskers"]:
        whisker.set_color(COLORS["blue"])
        whisker.set_linewidth(1.0)
    for cap in box["caps"]:
        cap.set_color(COLORS["blue"])
        cap.set_linewidth(1.0)

    ax.axhline(0.0, linestyle=":", linewidth=0.95, color=COLORS["zero"], alpha=0.9)
    ax.set_title("Final portfolio value distribution")
    ax.set_xlabel("$\\rho_{MM}$ multiplier")
    ax.set_ylabel("Final portfolio value")
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, "05_final_pv_distribution", formats, dpi)


def plot_drawdown_vs_rho(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = summary["rho_position"].to_numpy(dtype=float)
    y = summary["max_drawdown_portfolio_value_mean"].to_numpy(dtype=float)
    ci = summary["max_drawdown_portfolio_value_ci95"].to_numpy(dtype=float)

    shade_low_activity_regime(ax)
    ax.fill_between(
        x,
        y - ci,
        y + ci,
        color=COLORS["purple"],
        alpha=0.13,
        linewidth=0,
        label="95% CI",
    )
    ax.plot(
        x,
        y,
        marker="o",
        color=COLORS["purple"],
        markerfacecolor="white",
        markeredgewidth=1.8,
        markersize=5.5,
        linewidth=2.0,
        label="Mean max drawdown",
    )
    ax.axvline(2.5, linestyle="--", linewidth=0.95, color=COLORS["gray"], alpha=0.75)
    ax.set_title("Portfolio drawdown falls with $\\rho_{MM}$")
    ax.set_xlabel("$\\rho_{MM}$ multiplier")
    ax.set_ylabel("Mean max drawdown")
    ax.set_ylim(bottom=-10, top=max(y) * 1.12)
    set_rho_ticks(ax)
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, "06_drawdown_vs_rho", formats, dpi)


def write_manifest(
    out_dir: Path,
    *,
    input_dir: Path,
    episode_csv: Path,
    aggregate_manifest: Path,
    aggregate_payload: dict,
    combo: str,
    summary_csv: Path,
    action_csv: Path,
    metrics: pd.DataFrame,
    generated_files: Sequence[str],
    story_checks: dict[str, float | bool] | None,
) -> Path:
    payload = {
        "schema_version": 1,
        "purpose": "mm_risk_sweep_thesis_plots",
        "combo": combo,
        "rho_order": list(RHO_ORDER),
        "data_source": {
            "model_family": "learned_mm_risk_sweep",
            "time_period": aggregate_payload.get("time_period"),
            "env_config": aggregate_payload.get("env_config"),
            "aggregate_episode_csv": aggregate_payload.get("aggregate_episode_csv"),
            "selected_rows": int(len(metrics)),
            "source_summary_json_count": int(metrics["source_summary_json"].nunique()),
            "source_episode_csv_count": int(metrics["source_episode_csv"].nunique()),
        },
        "source_guard": {
            "requires_input_dir_marker": "mm_risk_sweep_all_test",
            "forbids_as_model_sources": True,
            "requires_combo_episode_csv_marker": f"_{combo}_episodes_",
        },
        "input_dir": str(input_dir),
        "episode_csv": str(episode_csv),
        "aggregate_manifest": str(aggregate_manifest),
        "summary_csv": str(summary_csv),
        "action_distribution_summary_csv": str(action_csv),
        "generated_files": list(generated_files),
        "ci_definition": "1.96 * episode standard error across LL episodes",
        "story_checks": story_checks or {},
    }
    path = out_dir / "plot_manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return path


def main() -> None:
    args = parse_args()
    configure_style()

    input_dir = args.input_dir
    out_dir = args.out_dir
    episode_csv = input_dir / "mm_risk_sweep_all_test_episode_metrics.csv"
    aggregate_manifest = input_dir / "mm_risk_sweep_all_manifest.json"
    aggregate_payload = read_json_required(aggregate_manifest)
    validate_test_input_source(input_dir, episode_csv, aggregate_manifest, aggregate_payload)

    metrics = prepare_episode_metrics(
        episode_csv,
        combo=args.combo,
        expected_episodes=args.expected_episodes,
    )
    validate_episode_source_paths(metrics, combo=args.combo)
    summary = build_summary(metrics)
    actions = action_bucket_summary(metrics, combo=args.combo)
    story_checks = None if args.skip_story_checks else validate_story_checks(summary)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "mm_risk_sweep_summary.csv"
    action_csv = out_dir / "action_distribution_summary.csv"
    summary.to_csv(summary_csv, index=False)
    actions.to_csv(action_csv, index=False)

    generated_files: list[str] = []
    generated_files.extend(plot_rhomm_vs_q2(summary, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_risk_return_frontier(summary, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_activity_collapse(summary, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_action_distribution(actions, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_final_pv_distribution(metrics, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_drawdown_vs_rho(summary, out_dir, args.formats, args.dpi))

    manifest_path = write_manifest(
        out_dir,
        input_dir=input_dir,
        episode_csv=episode_csv,
        aggregate_manifest=aggregate_manifest,
        aggregate_payload=aggregate_payload,
        combo=args.combo,
        summary_csv=summary_csv,
        action_csv=action_csv,
        metrics=metrics,
        generated_files=generated_files,
        story_checks=story_checks,
    )

    print(f"Wrote {len(generated_files)} figures to {out_dir}")
    print(f"Wrote summary CSV: {summary_csv}")
    print(f"Wrote action distribution CSV: {action_csv}")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
