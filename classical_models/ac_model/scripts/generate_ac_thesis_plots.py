#!/usr/bin/env python3
"""
Generate thesis-ready AC held-out test plots for the normalized risk scale.

Default input preference:
    outputs/ac/test_final_clean/
        policy_summary.csv
        episode_metrics.csv
        episode_plan.csv

Fallback input preference:
    results/AC/
        ac_test_policy_summary.csv
        ac_test_metrics.csv
        ac_test_episode_plan.csv

Outputs:
    01_ac_risk_cost_frontier.png/pdf
    02_ac_remaining_trajectory.png/pdf
    03_ac_paired_delta_slippage.png/pdf
    04_ac_slippage_distribution.png/pdf
    05_ac_episode_qc.png/pdf
    ac_risk_summary.csv
    ac_paired_delta_slippage.csv
    plot_manifest.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "jaxmarl_hft_matplotlib"))

import matplotlib.pyplot as plt  # noqa: E402


AC_MODEL_ROOT = Path(__file__).resolve().parents[1]
AC_SRC = AC_MODEL_ROOT / "src"
if AC_SRC.exists():
    sys.path.insert(0, str(AC_SRC))

from ac_benchmark.ac_policy import (  # noqa: E402
    DEFAULT_RISK_TO_KAPPA_MULTIPLIER,
    ac_holdings,
    risk_aversion_to_kappa_T,
    risk_label,
)
from ac_benchmark.metrics import bootstrap_mean_ci  # noqa: E402


DEFAULT_RISKS = (0.0, 0.25, 0.5, 1.0)

FRONTIER_X_ALIASES = (
    "avg_sq_remaining_mean",
    "avg_sq_remaining",
    "mean_avg_sq_remaining",
)
FRONTIER_Y_ALIASES = (
    "slippage_ticks_per_share_mean",
    "mean_slippage_ticks_per_share",
    "mean_slippage_ticks",
)
FRONTIER_Y_LO_ALIASES = (
    "slippage_ticks_per_share_ci95_lo",
    "mean_slippage_ticks_per_share_ci95_lo",
    "slippage_ci95_lo",
)
FRONTIER_Y_HI_ALIASES = (
    "slippage_ticks_per_share_ci95_hi",
    "mean_slippage_ticks_per_share_ci95_hi",
    "slippage_ci95_hi",
)

COLORS = {
    "blue": "#2563EB",
    "cyan": "#0891B2",
    "green": "#059669",
    "orange": "#D97706",
    "purple": "#7C3AED",
    "red": "#DC2626",
    "slate": "#334155",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "zero": "#94A3B8",
}
RISK_COLORS = {
    0.0: COLORS["blue"],
    0.25: COLORS["cyan"],
    0.5: COLORS["orange"],
    1.0: COLORS["purple"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate thesis-ready AC risk-scale plots.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory with policy_summary/episode_metrics/episode_plan CSVs. Defaults to test_final_clean, then results/AC.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <input-dir>/thesis_plots.",
    )
    parser.add_argument(
        "--split",
        choices=("test", "validation"),
        default="test",
        help="Which AC split to load when using results/AC prefixed filenames.",
    )
    parser.add_argument("--risk-aversion-grid", default="0,0.25,0.5,1")
    parser.add_argument("--risk-to-kappa-multiplier", type=float, default=DEFAULT_RISK_TO_KAPPA_MULTIPLIER)
    parser.add_argument("--task-size", type=int, default=None, help="Override task size for schedule reconstruction.")
    parser.add_argument("--n-steps", type=int, default=None, help="Override episode length for schedule reconstruction.")
    parser.add_argument("--lot-size", type=int, default=None, help="Override lot size for schedule reconstruction.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap replicates for paired delta CI.")
    parser.add_argument("--seed", type=int, default=7, help="Bootstrap random seed.")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], help="Figure formats to write.")
    parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI.")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow plotting with fewer than risk 0,0.25,0.5,1. Intended only for diagnostics.",
    )
    return parser.parse_args()


def parse_float_grid(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.replace(";", ",").split(",") if item.strip()]
    if not values:
        raise ValueError("risk-aversion-grid must contain at least one value")
    return values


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
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": COLORS["slate"],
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


def setup_axis(ax: plt.Axes, *, xgrid: bool = False) -> None:
    ax.grid(True, axis="both" if xgrid else "y")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["slate"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["slate"])
        ax.spines[spine].set_linewidth(0.85)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, formats: list[str], dpi: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        written.append(str(path))
    plt.close(fig)
    return written


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"CSV exists but is empty: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV has no rows: {path}")
    return df


def first_existing_column(df: pd.DataFrame, aliases: Iterable[str], *, required_for: str) -> str:
    for col in aliases:
        if col in df.columns:
            return col
    raise ValueError(f"{required_for} requires one of these columns: {list(aliases)}")


def path_candidates(input_dir: Path | None, split: str) -> list[Path]:
    if input_dir is not None:
        return [input_dir]
    if split == "test":
        return [Path("outputs/ac/test_final_clean"), Path("outputs/ac/test_benchmark"), Path("results/AC")]
    return [Path("outputs/ac/validation_final_clean"), Path("outputs/ac/validation_sweep"), Path("results/AC")]


def resolve_inputs(input_dir: Path | None, split: str) -> dict[str, Path]:
    errors: list[str] = []
    for base in path_candidates(input_dir, split):
        plain = {
            "base": base,
            "summary": base / "policy_summary.csv",
            "metrics": base / "episode_metrics.csv",
            "plan": base / "episode_plan.csv",
        }
        prefixed = {
            "base": base,
            "summary": base / f"ac_{split}_policy_summary.csv",
            "metrics": base / f"ac_{split}_metrics.csv",
            "plan": base / f"ac_{split}_episode_plan.csv",
        }
        for candidate in (plain, prefixed):
            required = [candidate["summary"], candidate["metrics"], candidate["plan"]]
            if all(path.exists() for path in required):
                return candidate
            errors.append(f"{base}: missing {[str(path) for path in required if not path.exists()]}")
    raise FileNotFoundError("Could not resolve AC inputs.\n" + "\n".join(errors))


def default_out_dir(inputs: dict[str, Path]) -> Path:
    return inputs["base"] / "thesis_plots"


def risk_display(value: float) -> str:
    return f"{float(value):.8g}"


def risk_color(value: float) -> str:
    for key, color in RISK_COLORS.items():
        if math.isclose(float(value), key, rel_tol=1e-12, abs_tol=1e-12):
            return color
    return COLORS["green"]


def policy_label(risk: float, kappa: float) -> str:
    if abs(float(risk)) < 1e-12:
        return "TWAP / AC risk 0"
    return f"AC risk {risk_display(risk)} ($\\kappa T={kappa:g}$)"


def short_label(risk: float) -> str:
    return "0" if abs(float(risk)) < 1e-12 else risk_display(risk)


def ensure_risk_columns(df: pd.DataFrame, *, name: str, multiplier: float) -> pd.DataFrame:
    out = df.copy()
    if "risk_aversion" in out.columns:
        out["risk_aversion"] = pd.to_numeric(out["risk_aversion"], errors="coerce")
    elif "kappa_T" in out.columns:
        out["risk_aversion"] = pd.to_numeric(out["kappa_T"], errors="coerce") / float(multiplier)
    else:
        raise ValueError(f"{name} must contain risk_aversion or kappa_T")

    out = out[np.isfinite(out["risk_aversion"])].copy()
    if out.empty:
        raise ValueError(f"{name} has no finite risk_aversion values")

    if "kappa_T" in out.columns:
        out["kappa_T"] = pd.to_numeric(out["kappa_T"], errors="coerce")
    else:
        out["kappa_T"] = out["risk_aversion"].map(lambda value: risk_aversion_to_kappa_T(value, multiplier))

    if "risk_aversion_label" not in out.columns:
        out["risk_aversion_label"] = out["risk_aversion"].map(risk_label)
    else:
        missing = out["risk_aversion_label"].isna() | out["risk_aversion_label"].astype(str).eq("")
        out.loc[missing, "risk_aversion_label"] = out.loc[missing, "risk_aversion"].map(risk_label)
    if "risk_to_kappa_multiplier" not in out.columns:
        out["risk_to_kappa_multiplier"] = float(multiplier)
    return out


def select_required_risks(df: pd.DataFrame, *, name: str, risks: list[float], multiplier: float, allow_partial: bool) -> pd.DataFrame:
    df = ensure_risk_columns(df, name=name, multiplier=multiplier)
    rows = []
    missing = []
    for risk in risks:
        part = df[np.isclose(df["risk_aversion"].to_numpy(dtype=float), risk)]
        if part.empty:
            missing.append(risk)
            continue
        rows.append(part.iloc[0].copy())
    if missing and not allow_partial:
        present = sorted(float(x) for x in df["risk_aversion"].dropna().unique())
        raise ValueError(
            f"{name} is missing required AC risk levels {missing}; present values are {present}. "
            "Re-run AC with --risk-aversion-grid 0,0.25,0.5,1."
        )
    if not rows:
        raise ValueError(f"{name} did not contain any requested risk levels")
    out = pd.DataFrame(rows).reset_index(drop=True)
    out["policy_label"] = [policy_label(float(r), float(k)) for r, k in zip(out["risk_aversion"], out["kappa_T"])]
    out["short_label"] = out["risk_aversion"].map(short_label)
    out["risk_order"] = out["risk_aversion"].map({risk: idx for idx, risk in enumerate(risks)})
    return out.sort_values("risk_order").reset_index(drop=True)


def filter_metrics(metrics: pd.DataFrame, *, risks: list[float], multiplier: float, allow_partial: bool) -> pd.DataFrame:
    metrics = ensure_risk_columns(metrics, name="episode metrics", multiplier=multiplier)
    if "slippage_ticks_per_share" not in metrics.columns:
        raise ValueError("episode metrics must contain slippage_ticks_per_share")
    keep = np.zeros(len(metrics), dtype=bool)
    missing = []
    for risk in risks:
        match = np.isclose(metrics["risk_aversion"].to_numpy(dtype=float), risk)
        if not match.any():
            missing.append(risk)
        keep |= match
    if missing and not allow_partial:
        present = sorted(float(x) for x in metrics["risk_aversion"].dropna().unique())
        raise ValueError(
            f"episode metrics are missing required AC risk levels {missing}; present values are {present}. "
            "Re-run AC with --risk-aversion-grid 0,0.25,0.5,1."
        )
    out = metrics[keep].copy()
    if out.empty:
        raise ValueError("episode metrics have no requested risk-level rows")
    return out


def get_numeric_scalar(df: pd.DataFrame, col: str, default: int | None) -> int:
    if default is not None:
        return int(default)
    if col in df.columns:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if not vals.empty:
            return int(vals.iloc[0])
    raise ValueError(f"Could not infer {col}; pass --{col.replace('_', '-')}")


def infer_episode_length(metrics: pd.DataFrame, plan: pd.DataFrame, override: int | None) -> int:
    if override is not None:
        return int(override)
    if "n_steps" in metrics.columns:
        vals = pd.to_numeric(metrics["n_steps"], errors="coerce").dropna()
        if not vals.empty:
            return int(vals.iloc[0])
    if "episode_length" in plan.columns:
        vals = pd.to_numeric(plan["episode_length"], errors="coerce").dropna()
        if not vals.empty:
            return int(vals.iloc[0])
    raise ValueError("Could not infer episode length; pass --n-steps")


def plot_frontier(summary: pd.DataFrame, out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    x_col = first_existing_column(summary, FRONTIER_X_ALIASES, required_for="frontier x-axis")
    y_col = first_existing_column(summary, FRONTIER_Y_ALIASES, required_for="frontier y-axis")
    lo_col = first_existing_column(summary, FRONTIER_Y_LO_ALIASES, required_for="frontier y CI")
    hi_col = first_existing_column(summary, FRONTIER_Y_HI_ALIASES, required_for="frontier y CI")

    df = summary.sort_values("risk_order").copy()
    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
    lo = pd.to_numeric(df[lo_col], errors="coerce").to_numpy(dtype=float)
    hi = pd.to_numeric(df[hi_col], errors="coerce").to_numpy(dtype=float)
    yerr = np.vstack([np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)])
    colors = [risk_color(risk) for risk in df["risk_aversion"]]

    fig, ax = plt.subplots(figsize=(6.8, 4.25))
    ax.plot(x, y, color=COLORS["slate"], linewidth=1.1, alpha=0.7, zorder=1)
    ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=COLORS["muted"], elinewidth=1.0, capsize=3, zorder=2)
    ax.scatter(x, y, s=48, color=colors, edgecolor="white", linewidth=0.9, zorder=3)
    for xi, yi, label in zip(x, y, df["short_label"]):
        ax.annotate(label, (xi, yi), xytext=(6, 5), textcoords="offset points", fontsize=8.8)
    ax.set_title("AC risk-cost frontier on held-out test episodes")
    ax.set_xlabel("Average squared remaining quantity")
    ax.set_ylabel("Mean slippage (ticks/share)")
    setup_axis(ax, xgrid=True)
    fig.tight_layout()
    return save_figure(fig, out_dir, "01_ac_risk_cost_frontier", formats, dpi)


def plot_remaining_trajectory(
    summary: pd.DataFrame,
    *,
    task_size: int,
    n_steps: int,
    lot_size: int,
    out_dir: Path,
    formats: list[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.8, 4.25))
    steps = np.arange(n_steps + 1)
    for _, row in summary.sort_values("risk_order").iterrows():
        risk = float(row["risk_aversion"])
        kappa = float(row["kappa_T"])
        path = ac_holdings(task_size=task_size, n_steps=n_steps, kappa_T=kappa)
        ax.plot(steps, path, linewidth=2.0, color=risk_color(risk), label=row["policy_label"])

    ax.set_title("AC remaining-quantity trajectories")
    ax.set_xlabel("Episode step")
    ax.set_ylabel("Remaining quantity")
    ax.set_xlim(0, n_steps)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    setup_axis(ax, xgrid=True)
    fig.tight_layout()
    return save_figure(fig, out_dir, "02_ac_remaining_trajectory", formats, dpi)


def compute_paired_deltas(metrics: pd.DataFrame, *, risks: list[float], n_boot: int, seed: int) -> pd.DataFrame:
    pair_col = "episode_key" if "episode_key" in metrics.columns else "episode_id"
    metric_col = "slippage_ticks_per_share"
    base = metrics[np.isclose(metrics["risk_aversion"].to_numpy(dtype=float), 0.0)][[pair_col, metric_col]].rename(
        columns={metric_col: "twap"}
    )
    if base.empty:
        raise ValueError("No risk 0 / TWAP rows found for paired deltas")

    rows = []
    for risk in risks:
        if abs(float(risk)) < 1e-12:
            continue
        part = metrics[np.isclose(metrics["risk_aversion"].to_numpy(dtype=float), risk)]
        if part.empty:
            continue
        comp = part[[pair_col, metric_col]].rename(columns={metric_col: "compare"})
        merged = pd.merge(base, comp, on=pair_col, how="inner")
        if merged.empty:
            raise ValueError(f"No paired episodes found for risk_aversion={risk:g} versus TWAP")
        diffs = pd.to_numeric(merged["compare"], errors="coerce") - pd.to_numeric(merged["twap"], errors="coerce")
        diffs = diffs[np.isfinite(diffs)]
        mean, lo, hi = bootstrap_mean_ci(diffs.to_numpy(dtype=float), n_boot=n_boot, seed=seed)
        row0 = part.iloc[0]
        rows.append(
            {
                "policy": policy_label(float(risk), float(row0["kappa_T"])),
                "compare_risk_aversion": float(risk),
                "compare_risk_aversion_label": risk_label(float(risk)),
                "compare_kappa_T": float(row0["kappa_T"]),
                "baseline_risk_aversion": 0.0,
                "baseline_kappa_T": 0.0,
                "n_pairs": int(len(diffs)),
                "mean_delta_slippage_ticks_per_share": float(mean),
                "ci95_lo": float(lo),
                "ci95_hi": float(hi),
            }
        )
    if not rows:
        raise ValueError("No nonzero risk levels available for paired delta plot")
    return pd.DataFrame(rows)


def plot_paired_delta(delta: pd.DataFrame, out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    df = delta.sort_values("compare_risk_aversion").copy()
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    x = np.arange(len(df))
    y = df["mean_delta_slippage_ticks_per_share"].to_numpy(dtype=float)
    lo = df["ci95_lo"].to_numpy(dtype=float)
    hi = df["ci95_hi"].to_numpy(dtype=float)
    yerr = np.vstack([np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)])
    colors = [risk_color(risk) for risk in df["compare_risk_aversion"]]
    ax.axhline(0.0, color=COLORS["zero"], linewidth=1.0)
    ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=COLORS["muted"], elinewidth=1.0, capsize=4)
    ax.scatter(x, y, s=56, color=colors, edgecolor="white", linewidth=0.9, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([short_label(risk) for risk in df["compare_risk_aversion"]])
    ax.set_title("Paired slippage difference relative to TWAP")
    ax.set_xlabel("AC risk aversion")
    ax.set_ylabel("Delta slippage (ticks/share)")
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, "03_ac_paired_delta_slippage", formats, dpi)


def plot_slippage_distribution(metrics: pd.DataFrame, risks: list[float], out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    values: list[np.ndarray] = []
    labels: list[str] = []
    colors: list[str] = []
    for risk in risks:
        part = metrics[np.isclose(metrics["risk_aversion"].to_numpy(dtype=float), risk)]
        if part.empty:
            continue
        vals = pd.to_numeric(part["slippage_ticks_per_share"], errors="coerce").dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            values.append(vals)
            labels.append(short_label(risk))
            colors.append(risk_color(risk))
    if not values:
        raise ValueError("No finite slippage values available for distribution plot")

    fig, ax = plt.subplots(figsize=(6.8, 4.25))
    boxplot_kwargs = {"showfliers": False, "patch_artist": True, "widths": 0.55, "whis": (1, 99)}
    label_param = "tick_labels" if "tick_labels" in inspect.signature(ax.boxplot).parameters else "labels"
    boxplot_kwargs[label_param] = labels
    box = ax.boxplot(values, **boxplot_kwargs)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
        patch.set_edgecolor(COLORS["slate"])
        patch.set_linewidth(0.85)
    for key in ("whiskers", "caps", "medians"):
        for artist in box[key]:
            artist.set_color(COLORS["slate"])
            artist.set_linewidth(0.9)
    all_vals = np.concatenate(values)
    p01, p99 = np.quantile(all_vals, [0.01, 0.99])
    if math.isfinite(p01) and math.isfinite(p99) and p99 > p01:
        margin = 0.05 * (p99 - p01)
        ax.set_ylim(p01 - margin, p99 + margin)
    ax.set_title("Distribution of AC execution slippage")
    ax.set_xlabel("AC risk aversion")
    ax.set_ylabel("Slippage (ticks/share)")
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, "04_ac_slippage_distribution", formats, dpi)


def annotate_bars(ax: plt.Axes, values: Iterable[int]) -> None:
    y_min, y_max = ax.get_ylim()
    offset = 0.015 * max(y_max - y_min, 1.0)
    for patch, value in zip(ax.patches, values):
        ax.text(
            patch.get_x() + patch.get_width() / 2.0,
            max(float(value), 0.0) + offset,
            f"{int(value):,}",
            ha="center",
            va="bottom",
            fontsize=8.8,
        )


def infer_cross_day_count(plan: pd.DataFrame, metrics: pd.DataFrame) -> tuple[int, str]:
    for col in ("cross_day", "is_cross_day", "crosses_day"):
        if col in plan.columns:
            raw = plan[col]
            if raw.dtype == bool:
                return int(raw.sum()), col
            return int(raw.astype(str).str.lower().isin({"true", "1", "yes", "y"}).sum()), col

    if {"start_date", "end_date"}.issubset(plan.columns):
        return int((plan["start_date"].astype(str) != plan["end_date"].astype(str)).sum()), "start_date/end_date"
    if {"date", "end_date"}.issubset(plan.columns):
        return int((plan["date"].astype(str) != plan["end_date"].astype(str)).sum()), "date/end_date"

    timestamp_source = plan
    source_name = "episode_plan timestamps"
    if not {"start_timestamp", "end_timestamp"}.issubset(timestamp_source.columns):
        if {"start_timestamp", "end_timestamp"}.issubset(metrics.columns):
            pair_col = "episode_key" if "episode_key" in metrics.columns else "episode_id"
            timestamp_source = metrics.drop_duplicates(pair_col)
            source_name = "episode_metrics timestamps"

    if {"start_timestamp", "end_timestamp"}.issubset(timestamp_source.columns):
        start = pd.to_numeric(timestamp_source["start_timestamp"], errors="coerce")
        end = pd.to_numeric(timestamp_source["end_timestamp"], errors="coerce")
        valid = start.notna() & end.notna()
        if valid.any():
            start_day = np.floor(start[valid].to_numpy(dtype=float) / 86400.0)
            end_day = np.floor(end[valid].to_numpy(dtype=float) / 86400.0)
            cross = (end[valid].to_numpy(dtype=float) < start[valid].to_numpy(dtype=float)) | (start_day != end_day)
            return int(cross.sum()), source_name

    return 0, "accepted single-day episode plan"


def plot_episode_qc(plan: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path, formats: list[str], dpi: int) -> tuple[list[str], dict[str, object]]:
    if "direction" not in plan.columns:
        raise ValueError("episode plan must contain direction")
    directions = plan["direction"].astype(str).str.lower()
    buy_count = int((directions == "buy").sum())
    sell_count = int((directions == "sell").sum())
    cross_day_count, cross_day_source = infer_cross_day_count(plan, metrics)
    same_day_count = int(len(plan) - cross_day_count)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
    direction_counts = [buy_count, sell_count]
    axes[0].bar(["buy", "sell"], direction_counts, color=[COLORS["cyan"], COLORS["orange"]], width=0.56)
    axes[0].set_title("Direction balance")
    axes[0].set_ylabel("Episodes")
    setup_axis(axes[0])
    annotate_bars(axes[0], direction_counts)

    validity_counts = [same_day_count, cross_day_count]
    axes[1].bar(["same-day", "cross-day"], validity_counts, color=[COLORS["green"], COLORS["red"]], width=0.56)
    axes[1].set_title("Episode validity")
    axes[1].set_ylabel("Episodes")
    setup_axis(axes[1])
    annotate_bars(axes[1], validity_counts)

    fig.tight_layout()
    written = save_figure(fig, out_dir, "05_ac_episode_qc", formats, dpi)
    qc = {
        "buy_episodes": buy_count,
        "sell_episodes": sell_count,
        "cross_day_episodes": cross_day_count,
        "same_day_episodes": same_day_count,
        "cross_day_source": cross_day_source,
    }
    return written, qc


def main() -> None:
    args = parse_args()
    configure_style()
    risks = parse_float_grid(args.risk_aversion_grid)
    inputs = resolve_inputs(args.input_dir, args.split)
    out_dir = args.out_dir or default_out_dir(inputs)

    summary_raw = read_csv_required(inputs["summary"])
    metrics_raw = read_csv_required(inputs["metrics"])
    plan = read_csv_required(inputs["plan"])

    summary = select_required_risks(
        summary_raw,
        name="policy summary",
        risks=risks,
        multiplier=args.risk_to_kappa_multiplier,
        allow_partial=args.allow_partial,
    )
    metrics = filter_metrics(
        metrics_raw,
        risks=risks,
        multiplier=args.risk_to_kappa_multiplier,
        allow_partial=args.allow_partial,
    )

    task_size = get_numeric_scalar(metrics, "task_size", args.task_size)
    n_steps = infer_episode_length(metrics, plan, args.n_steps)
    lot_size = get_numeric_scalar(metrics, "lot_size", args.lot_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "ac_risk_summary.csv"
    summary.to_csv(summary_path, index=False)

    paired_delta = compute_paired_deltas(metrics, risks=risks, n_boot=args.n_boot, seed=args.seed)
    paired_path = out_dir / "ac_paired_delta_slippage.csv"
    paired_delta.to_csv(paired_path, index=False)

    written: list[str] = []
    written.extend(plot_frontier(summary, out_dir, args.formats, args.dpi))
    written.extend(
        plot_remaining_trajectory(
            summary,
            task_size=task_size,
            n_steps=n_steps,
            lot_size=lot_size,
            out_dir=out_dir,
            formats=args.formats,
            dpi=args.dpi,
        )
    )
    written.extend(plot_paired_delta(paired_delta, out_dir, args.formats, args.dpi))
    written.extend(plot_slippage_distribution(metrics, risks, out_dir, args.formats, args.dpi))
    qc_written, qc = plot_episode_qc(plan, metrics, out_dir, args.formats, args.dpi)
    written.extend(qc_written)

    manifest = {
        "inputs": {key: str(path) for key, path in inputs.items() if key != "base" and path.exists()},
        "split": args.split,
        "risk_aversion_grid": risks,
        "risk_to_kappa_multiplier": float(args.risk_to_kappa_multiplier),
        "derived_kappa_T_grid": [risk_aversion_to_kappa_T(risk, args.risk_to_kappa_multiplier) for risk in risks],
        "task_size": task_size,
        "n_steps": n_steps,
        "lot_size": lot_size,
        "qc": qc,
        "outputs": written + [str(summary_path), str(paired_path)],
    }
    manifest_path = out_dir / "plot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote {len(written)} thesis plot files to {out_dir}")
    for path in written:
        print(path)
    print(summary_path)
    print(paired_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
