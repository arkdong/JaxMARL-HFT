#!/usr/bin/env python3
"""
Generate readability-focused MM risk-sweep figures in an isolated output path.

This script intentionally does not import or modify
`scripts/generate_mm_risk_sweep_thesis_plots.py`. It consumes the existing
summary artifacts plus the raw episode CSV for the final-PV distribution, then
writes a modernized figure set and caption notes under:

    results/MM_risk_sweep/readable_thesis_plots/
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import textwrap
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "jaxmarl_hft_matplotlib"),
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, PercentFormatter  # noqa: E402


DEFAULT_SUMMARY_CSV = Path("results/MM_risk_sweep/thesis_plots/mm_risk_sweep_summary.csv")
DEFAULT_ACTION_CSV = Path("results/MM_risk_sweep/thesis_plots/action_distribution_summary.csv")
DEFAULT_BOOTSTRAP_CI_CSV = Path("results/MM_risk_sweep/bootstrap_ci/mm_risk_sweep_bootstrap_ci.csv")
DEFAULT_EPISODE_CSV = Path(
    "runs/mm_risk_sweep_all_test_24327065/results/mm_risk_sweep_all_test/"
    "mm_risk_sweep_all_test_episode_metrics.csv"
)
DEFAULT_OUT_DIR = Path("results/MM_risk_sweep/readable_thesis_plots")

RHO_ORDER = ("rho0", "rho0p1", "rho0p25", "rho0p5", "rho0p75", "rho1", "rho2", "rho4")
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
ACTION_BUCKETS = ("action_0", "actions_5_6", "action_9", "other_actions")

COLORS = {
    "blue": "#2563EB",
    "blue_light": "#BFDBFE",
    "green": "#059669",
    "green_light": "#A7F3D0",
    "orange": "#D97706",
    "orange_light": "#FED7AA",
    "rose": "#E11D48",
    "purple": "#7C3AED",
    "gray": "#64748B",
    "slate": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "spine": "#334155",
    "band": "#F1F5F9",
    "zero": "#94A3B8",
}

AXIS_RHO_LABEL = r"$\rho_{\mathrm{MM}}/\rho_{\mathrm{MM}}^*$"
# One size for all four panels of the thesis 2x2 grid figure, so the
# subfigures align row-by-row when included at equal widths.
PANEL_SIZE = (5.0, 3.8)
WIDE_PANEL_SIZE = (5.25, 3.55)


FIGURE_CAPTIONS = {
    "01_rhomm_vs_mean_q2_readable": (
        "Mean squared inventory by market-maker risk multiplier. Points show the "
        "learned--learned held-out test mean over 4096 episodes per coefficient; "
        "the band is the 95% bootstrap confidence interval. The vertical divider "
        "marks the transition between the active coefficients "
        r"(\rho_{\mathrm{MM}}\leq0.25\rho_{\mathrm{MM}}^*)" " and the low-activity "
        "coefficients " r"(\rho_{\mathrm{MM}}\geq0.5\rho_{\mathrm{MM}}^*)" ". "
        "The sharp post-transition drop should therefore be interpreted together "
        "with the activity diagnostics, not as inventory control alone."
    ),
    "02_risk_return_frontier_readable": (
        "Risk-return frontier for the same learned--learned test episodes. The "
        "horizontal axis uses a log scale because mean squared inventory spans "
        "three orders of magnitude. Moving from 0 to "
        r"0.25\rho_{\mathrm{MM}}^*" " improves inventory risk while the policy "
        "remains active; points at and above "
        r"0.5\rho_{\mathrm{MM}}^*" " occupy a near-zero-inventory, low-activity "
        "corner."
    ),
    "03_activity_collapse_readable": (
        "Activity mechanism behind the inventory-risk reduction. The top panel "
        "shows no-trade and quote-submission rates on a 0-100% axis; the bottom "
        "panel shows market share on its own 0-10% axis so that the small but "
        "economically relevant market-share decline remains visible. The no-trade "
        "rate jumps from about 6.5% to 95.9% between "
        r"0.25\rho_{\mathrm{MM}}^*" " and " r"0.5\rho_{\mathrm{MM}}^*" "."
    ),
    "04_action_distribution_by_rho_readable": (
        "Market-making action mix by risk multiplier. Raw action IDs are decoded "
        "into economically interpretable groups: two-sided quoting, directional "
        "quoting, hold/no-trade, and other quote actions. High risk aversion "
        "changes the policy from mostly quoting to mostly hold/no-trade actions."
    ),
    "05_final_pv_distribution_readable": (
        "Per-episode final portfolio-value distribution by risk multiplier. The "
        "vertical axis is symmetric-log with a linear region inside +/-1, the box "
        "shows the interquartile range, whiskers show the 5th-95th percentiles, "
        "the line is the median, and the diamond is the mean. The high-risk "
        "coefficients are less dispersed largely because the policy rarely trades."
    ),
    "06_drawdown_vs_rho_readable": (
        "Mean maximum drawdown by risk multiplier, shown on a log scale because "
        "drawdowns fall by roughly two orders of magnitude after the activity "
        "collapse. The band is the 95% bootstrap confidence interval over the "
        "4096 held-out episodes per coefficient."
    ),
}


PLOT_ANALYSIS_NOTES = [
    "The original figures use small 9-point labels and legends despite being included as half-width thesis subfigures, so text scales down aggressively in the compiled PDF.",
    "Several labels are terse or notation-heavy, for example `Mean Q^2` and `Rate / share`; they are clearer when the metric, unit, and axis scale are stated directly.",
    "The low-activity shaded region is visually useful but was not decoded consistently in legends or panel-level text, which makes high-rho points look unambiguously best unless the reader already knows the mechanism.",
    "The activity panel puts market share on the same 0-100% axis as no-trade and quote-submission rates, compressing the market-share series near zero; the replacement splits the figure into two stacked panels with separate percentage axes instead of using a dual-axis chart.",
    "The drawdown panel (06) repeats the cliff shape of panel 01 and the dispersion message of panel 05; it is generated for completeness but the recommendation is to cite its numbers in the text instead of including it as a figure.",
    "The action-distribution legend uses raw action IDs; decoding them into two-sided quote, directional quote, hold/no-trade, and other quote actions makes the mechanism readable without hunting through the text.",
    "The current final-PV plot is linear, while the thesis caption says it is symmetric-log and that the box convention is decoded on the figure. The replacement makes the scale and box convention explicit.",
    "The risk-return frontier spans roughly three orders of magnitude in inventory risk, so a log-scaled x-axis is clearer than a tiny zoom inset with small labels.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate isolated readability-focused MM risk-sweep figures.",
    )
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--action-csv", type=Path, default=DEFAULT_ACTION_CSV)
    parser.add_argument("--bootstrap-ci-csv", type=Path, default=DEFAULT_BOOTSTRAP_CI_CSV)
    parser.add_argument("--episode-csv", type=Path, default=DEFAULT_EPISODE_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--combo", default="LL")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=320)
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 320,
            "font.family": "DejaVu Sans",
            "font.size": 11.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 12.6,
            "axes.labelsize": 11.4,
            "axes.titleweight": "semibold",
            "axes.labelcolor": COLORS["slate"],
            "axes.edgecolor": COLORS["spine"],
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": COLORS["slate"],
            "ytick.color": COLORS["slate"],
            "xtick.labelsize": 10.2,
            "ytick.labelsize": 10.2,
            "legend.fontsize": 9.6,
            "legend.title_fontsize": 9.8,
            "legend.frameon": True,
            "legend.framealpha": 0.96,
            "legend.facecolor": "white",
            "legend.edgecolor": COLORS["grid"],
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "grid.alpha": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input is missing: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required input is empty: {path}")


def rho_display(label: str) -> str:
    return RHO_TICK_LABELS.get(label, label)


def rho_tick_labels() -> list[str]:
    return [rho_display(label) for label in RHO_ORDER]


def percent_fmt(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def compact_number(value: float, _pos: int | None = None) -> str:
    abs_value = abs(value)
    if abs_value >= 100:
        return f"{value:.0f}"
    if abs_value >= 10:
        return f"{value:.0f}"
    if abs_value >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if abs_value == 0:
        return "0"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def ordered_by_rho(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rho_label"] = out["rho_label"].astype(str)
    missing = [label for label in RHO_ORDER if label not in set(out["rho_label"])]
    if missing:
        raise ValueError(f"Missing rho labels: {missing}")
    order = {label: idx for idx, label in enumerate(RHO_ORDER)}
    out["rho_position"] = out["rho_label"].map(order).astype(int)
    out["rho_multiplier"] = out["rho_label"].map(RHO_MULTIPLIERS).astype(float)
    return out[out["rho_label"].isin(RHO_ORDER)].sort_values("rho_position").reset_index(drop=True)


def load_summary(summary_csv: Path, bootstrap_ci_csv: Path) -> pd.DataFrame:
    require_file(summary_csv)
    summary = ordered_by_rho(pd.read_csv(summary_csv))
    if bootstrap_ci_csv.exists() and bootstrap_ci_csv.stat().st_size > 0:
        ci_cols = [
            "rho_label",
            "mean_squared_inventory_ci_low",
            "mean_squared_inventory_ci_high",
            "final_portfolio_value_ci_low",
            "final_portfolio_value_ci_high",
            "max_drawdown_portfolio_value_ci_low",
            "max_drawdown_portfolio_value_ci_high",
        ]
        boot = pd.read_csv(bootstrap_ci_csv)
        missing_ci_cols = [col for col in ci_cols if col not in boot.columns]
        if missing_ci_cols:
            raise ValueError(f"{bootstrap_ci_csv} is missing columns: {missing_ci_cols}")
        summary = summary.merge(boot[ci_cols], on="rho_label", how="left")
    return summary


def load_actions(action_csv: Path) -> pd.DataFrame:
    require_file(action_csv)
    actions = ordered_by_rho(pd.read_csv(action_csv))
    missing_cols = [col for col in ACTION_BUCKETS if col not in actions.columns]
    if missing_cols:
        raise ValueError(f"{action_csv} is missing action buckets: {missing_cols}")
    return actions


def load_final_pv_episode_values(episode_csv: Path, combo: str) -> pd.DataFrame:
    require_file(episode_csv)
    usecols = ["restore_run", "combo", "final_portfolio_value"]
    episodes = pd.read_csv(episode_csv, usecols=usecols)
    episodes = episodes[
        (episodes["combo"].astype(str) == combo)
        & (episodes["restore_run"].astype(str).isin(RHO_ORDER))
    ].copy()
    if episodes.empty:
        raise ValueError(f"No final-PV episode values found for combo={combo!r}")
    episodes = episodes.rename(columns={"restore_run": "rho_label"})
    return ordered_by_rho(episodes)


def ci_bounds(summary: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    low_col = f"{metric}_ci_low"
    high_col = f"{metric}_ci_high"
    mean_col = f"{metric}_mean"
    halfwidth_col = f"{metric}_ci95"
    if low_col in summary.columns and high_col in summary.columns:
        low = pd.to_numeric(summary[low_col], errors="coerce")
        high = pd.to_numeric(summary[high_col], errors="coerce")
        if not low.isna().any() and not high.isna().any():
            return low.to_numpy(dtype=float), high.to_numpy(dtype=float)
    if mean_col not in summary.columns or halfwidth_col not in summary.columns:
        raise ValueError(f"Cannot derive confidence interval for metric {metric!r}")
    mean = summary[mean_col].to_numpy(dtype=float)
    halfwidth = summary[halfwidth_col].to_numpy(dtype=float)
    return mean - halfwidth, mean + halfwidth


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        written.append(str(path))
    plt.close(fig)
    return written


def setup_axis(ax: plt.Axes, *, xgrid: bool = False, ygrid: bool = True) -> None:
    if ygrid:
        ax.grid(True, axis="y")
    if xgrid:
        ax.grid(True, axis="x", linewidth=0.55, alpha=0.55)
    ax.set_axisbelow(True)
    ax.margins(x=0.03)
    ax.tick_params(axis="both", length=3.8, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.9)


def set_rho_ticks(ax: plt.Axes) -> None:
    ax.set_xticks(np.arange(len(RHO_ORDER)))
    ax.set_xticklabels(rho_tick_labels())


def shade_low_activity_regime(ax: plt.Axes, *, label: bool = True) -> None:
    ax.axvspan(2.5, len(RHO_ORDER) - 0.5, color=COLORS["band"], alpha=0.9, zorder=0)
    ax.axvline(2.5, color=COLORS["gray"], linestyle="--", linewidth=1.05, alpha=0.85, zorder=1)
    if label:
        ymin, ymax = ax.get_ylim()
        ax.text(
            4.95,
            ymin + 0.87 * (ymax - ymin),
            "low-activity\nregime",
            ha="center",
            va="top",
            color=COLORS["muted"],
            fontsize=9.2,
        )


def label_point(
    ax: plt.Axes,
    x: float,
    y: float,
    label: str,
    *,
    dx: float = 5,
    dy: float = 4,
    color: str = COLORS["slate"],
    size: float = 8.8,
) -> None:
    ax.annotate(
        label,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        fontsize=size,
        ha="left" if dx >= 0 else "right",
        va="bottom" if dy >= 0 else "top",
    )


def plot_rhomm_vs_q2(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = summary["rho_position"].to_numpy(dtype=float)
    y = summary["mean_squared_inventory_mean"].to_numpy(dtype=float)
    low, high = ci_bounds(summary, "mean_squared_inventory")

    ax.fill_between(x, low, high, color=COLORS["blue_light"], alpha=0.62, linewidth=0)
    ax.plot(x, y, color=COLORS["gray"], linewidth=1.25, alpha=0.65, zorder=2)

    active = summary["rho_multiplier"] <= 0.25
    inactive = summary["rho_multiplier"] >= 0.5
    ax.scatter(
        x[active],
        y[active],
        s=48,
        marker="o",
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.9,
        zorder=3,
        label=r"Active: $\rho_{\mathrm{MM}}\leq0.25\rho^*$",
    )
    ax.scatter(
        x[inactive],
        y[inactive],
        s=48,
        marker="s",
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.9,
        zorder=3,
        label=r"Low activity: $\rho_{\mathrm{MM}}\geq0.5\rho^*$",
    )
    ax.set_ylim(-8, max(high) * 1.12)
    shade_low_activity_regime(ax, label=False)

    baseline = summary.loc[summary["rho_label"] == "rho0", "mean_squared_inventory_mean"].iloc[0]
    moderate = summary.loc[summary["rho_label"] == "rho0p25", "mean_squared_inventory_mean"].iloc[0]
    drop_pct = 100.0 * (1.0 - moderate / baseline)
    label_point(ax, 0, baseline, f"{baseline:.0f}", dx=5, dy=7, color=COLORS["blue"])
    label_point(ax, 2, moderate, f"{drop_pct:.0f}% lower", dx=7, dy=7, color=COLORS["blue"])
    label_point(ax, 3, y[3], f"{y[3]:.2f}", dx=7, dy=6, color=COLORS["orange"])

    ax.set_title("Inventory risk falls with risk aversion", pad=8)
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Mean squared inventory\n" + r"$\mathbb{E}[Q_t^2]$ (shares$^2$)")
    set_rho_ticks(ax)
    setup_axis(ax)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["blue"],
            markeredgecolor="white",
            markersize=7.0,
            label=r"Active regime ($\rho_{\mathrm{MM}}\leq0.25\rho^*$)",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=COLORS["orange"],
            markeredgecolor="white",
            markersize=7.0,
            label=r"Low activity ($\geq0.5\rho^*$, shaded)",
        ),
        Patch(facecolor=COLORS["blue_light"], edgecolor="none", alpha=0.7, label="95% bootstrap CI"),
    ]
    ax.legend(handles=handles, loc="upper right", borderpad=0.55, handlelength=1.3)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "01_rhomm_vs_mean_q2_readable", formats, dpi)


def plot_risk_return_frontier(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = summary["mean_squared_inventory_mean"].to_numpy(dtype=float)
    y = summary["final_portfolio_value_mean"].to_numpy(dtype=float)
    active = summary["rho_multiplier"] <= 0.25
    inactive = summary["rho_multiplier"] >= 0.5

    ax.plot(x, y, color=COLORS["gray"], linewidth=1.15, alpha=0.55, zorder=1)
    ax.scatter(
        x[active],
        y[active],
        s=54,
        marker="o",
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.8,
        label=r"Active regime ($\leq0.25\rho^*$)",
        zorder=3,
    )
    ax.scatter(
        x[inactive],
        y[inactive],
        s=54,
        marker="s",
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.8,
        label=r"Low-activity regime ($\geq0.5\rho^*$)",
        zorder=3,
    )
    offsets = {
        "rho0": (-8, 6),
        "rho0p1": (7, -4),
        "rho0p25": (7, 6),
        "rho0p5": (9, -4),
        "rho0p75": (6, -14),
        "rho1": (-15, -4),
        "rho2": (-3, 8),
        "rho4": (-14, -3),
    }
    for _, row in summary.iterrows():
        dx, dy = offsets.get(str(row["rho_label"]), (6, 5))
        label_point(
            ax,
            float(row["mean_squared_inventory_mean"]),
            float(row["final_portfolio_value_mean"]),
            rho_display(str(row["rho_label"])),
            dx=dx,
            dy=dy,
            size=8.5,
            color=COLORS["muted"],
        )

    ax.axhline(0.0, color=COLORS["zero"], linestyle=":", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlim(0.16, 380)
    ax.set_ylim(min(y) - 4.0, 3.2)
    ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 10, 100, 300]))
    ax.xaxis.set_major_formatter(FuncFormatter(compact_number))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title("Risk-return frontier by activity regime", pad=8)
    ax.set_xlabel("Inventory risk: mean " + r"$\mathbb{E}[Q_t^2]$ (log scale)")
    ax.set_ylabel("Mean final portfolio value")
    setup_axis(ax, xgrid=True)
    ax.legend(loc="lower left", borderpad=0.55, handlelength=1.2)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "02_risk_return_frontier_readable", formats, dpi)


def plot_activity_collapse(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, (ax, ax2) = plt.subplots(
        2,
        1,
        figsize=(PANEL_SIZE[0], 3.58),
        sharex=True,
        gridspec_kw={"height_ratios": [1.75, 1.0], "hspace": 0.14},
    )
    x = summary["rho_position"].to_numpy(dtype=float)

    ax.plot(
        x,
        summary["no_trade_rate_mm_mean"],
        marker="o",
        markersize=5.0,
        markerfacecolor="white",
        markeredgewidth=1.5,
        color=COLORS["orange"],
        linewidth=2.0,
        label="No-trade rate",
        zorder=3,
    )
    ax.plot(
        x,
        summary["order_submission_rate_mm_mean"],
        marker="s",
        markersize=5.0,
        markerfacecolor="white",
        markeredgewidth=1.5,
        color=COLORS["blue"],
        linewidth=2.0,
        label="Quote-submission rate",
        zorder=3,
    )
    ax.set_ylim(-0.04, 1.04)

    ax2.plot(
        x,
        summary["mean_market_share_mean"],
        marker="^",
        markersize=5.2,
        markerfacecolor="white",
        markeredgewidth=1.5,
        color=COLORS["green"],
        linewidth=1.9,
        label="Market share",
        zorder=3,
    )
    ax2.set_ylim(0.0, 0.105)

    shade_low_activity_regime(ax, label=False)
    shade_low_activity_regime(ax2, label=False)
    ax.text(
        4.95,
        0.86,
        "low-activity\nregime",
        ha="center",
        va="top",
        color=COLORS["muted"],
        fontsize=9.2,
    )

    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))

    ax.set_title("Activity collapses at the transition", pad=8)
    ax2.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Decision-step rate")
    ax2.set_ylabel("Market share")
    set_rho_ticks(ax2)
    setup_axis(ax)
    setup_axis(ax2)
    ax.legend(loc="center right", borderpad=0.55, handlelength=1.4)
    ax2.legend(loc="upper right", borderpad=0.5, handlelength=1.4)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "03_activity_collapse_readable", formats, dpi)


def plot_action_distribution(
    actions: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(PANEL_SIZE[0], 4.35))
    x = np.arange(len(actions))
    bottom = np.zeros(len(actions))
    colors = {
        "action_0": COLORS["blue"],
        "actions_5_6": COLORS["green"],
        "action_9": COLORS["orange"],
        "other_actions": "#CBD5E1",
    }
    labels = {
        "action_0": "Two-sided quote (0)",
        "actions_5_6": "Directional quote (5-6)",
        "action_9": "Hold/no-trade (9)",
        "other_actions": "Other quote actions",
    }

    for col in ACTION_BUCKETS:
        values = actions[col].to_numpy(dtype=float)
        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.66,
            color=colors[col],
            edgecolor="white",
            linewidth=0.8,
            label=labels[col],
        )
        for idx, value in enumerate(values):
            if value >= 18.0:
                text_color = COLORS["slate"] if col == "other_actions" else "white"
                ax.text(
                    x[idx],
                    bottom[idx] + value / 2.0,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.6,
                    fontweight="semibold",
                )
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(rho_tick_labels())
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100.0))
    ax.set_title("Action mix flips to hold/no-trade", pad=8)
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Decision-step share")
    setup_axis(ax)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=2,
        columnspacing=1.0,
        handlelength=1.1,
        borderpad=0.55,
        frameon=True,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.84, bottom=0.35)
    return save_figure(fig, out_dir, "04_action_distribution_by_rho_readable", formats, dpi)


def plot_final_pv_distribution(
    episodes: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    data = [
        episodes.loc[episodes["rho_label"] == label, "final_portfolio_value"].to_numpy(dtype=float)
        for label in RHO_ORDER
    ]
    fig, ax = plt.subplots(figsize=(WIDE_PANEL_SIZE[0], 4.05))
    box = ax.boxplot(
        data,
        tick_labels=rho_tick_labels(),
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        whis=(5, 95),
        widths=0.56,
        medianprops={"color": COLORS["slate"], "linewidth": 1.35},
        meanprops={
            "marker": "D",
            "markerfacecolor": COLORS["orange"],
            "markeredgecolor": "white",
            "markeredgewidth": 0.65,
            "markersize": 4.9,
        },
    )
    for patch in box["boxes"]:
        patch.set_facecolor(COLORS["blue_light"])
        patch.set_alpha(0.72)
        patch.set_edgecolor(COLORS["blue"])
        patch.set_linewidth(1.05)
    for key in ("whiskers", "caps"):
        for artist in box[key]:
            artist.set_color(COLORS["blue"])
            artist.set_linewidth(1.0)

    all_values = np.concatenate(data)
    lower = min(float(np.quantile(all_values, 0.045)), -2.0)
    upper = max(float(np.quantile(all_values, 0.955)), 2.0)
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.85)
    ax.set_ylim(lower * 1.15, upper * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(compact_number))
    ax.axhline(0.0, color=COLORS["zero"], linestyle=":", linewidth=1.0)

    ax.set_title("Final portfolio value compresses as trading stops", pad=8)
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Final portfolio value\n(symlog, linear inside +/-1)")
    setup_axis(ax)
    handles = [
        Patch(facecolor=COLORS["blue_light"], edgecolor=COLORS["blue"], alpha=0.72, label="IQR"),
        Line2D([0], [0], color=COLORS["slate"], linewidth=1.35, label="Median"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=COLORS["orange"],
            markeredgecolor="white",
            markersize=5.2,
            label="Mean",
        ),
        Line2D([0], [0], color=COLORS["blue"], linewidth=1.0, label="5th-95th pct."),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.02),
        ncol=4,
        columnspacing=1.0,
        handlelength=1.1,
        borderpad=0.5,
        frameon=True,
    )
    fig.subplots_adjust(left=0.15, right=0.98, top=0.9, bottom=0.3)
    return save_figure(fig, out_dir, "05_final_pv_distribution_readable", formats, dpi)


def plot_drawdown_vs_rho(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = summary["rho_position"].to_numpy(dtype=float)
    y = summary["max_drawdown_portfolio_value_mean"].to_numpy(dtype=float)
    low, high = ci_bounds(summary, "max_drawdown_portfolio_value")

    ax.fill_between(x, low, high, color=COLORS["orange_light"], alpha=0.78, linewidth=0)
    ax.plot(
        x,
        y,
        marker="o",
        markersize=5.4,
        markerfacecolor="white",
        markeredgewidth=1.6,
        color=COLORS["rose"],
        linewidth=2.0,
        label="Mean max drawdown",
        zorder=3,
    )
    ax.set_yscale("log")
    ax.set_ylim(1.5, max(high) * 1.18)
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 25, 50, 100, 250, 500]))
    ax.yaxis.set_major_formatter(FuncFormatter(compact_number))
    shade_low_activity_regime(ax, label=False)

    ax.set_title("Drawdown falls after the activity cliff", pad=8)
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Mean maximum drawdown\n(log scale)")
    set_rho_ticks(ax)
    setup_axis(ax)
    handles = [
        Line2D([0], [0], color=COLORS["rose"], marker="o", markerfacecolor="white", linewidth=2.0, label="Mean drawdown"),
        Patch(facecolor=COLORS["orange_light"], edgecolor="none", alpha=0.78, label="95% bootstrap CI"),
        Patch(facecolor=COLORS["band"], edgecolor="none", label="Low-activity regime"),
    ]
    ax.legend(handles=handles, loc="upper right", borderpad=0.55, handlelength=1.2)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "06_drawdown_vs_rho_readable", formats, dpi)


def write_caption_notes(out_dir: Path) -> Path:
    path = out_dir / "caption_suggestions.md"
    lines = [
        "# MM Risk-Sweep Figure Readability Notes",
        "",
        "## Current Plot Analysis",
        "",
    ]
    lines.extend(f"- {note}" for note in PLOT_ANALYSIS_NOTES)
    lines.extend(["", "## Suggested Captions", ""])
    for stem, caption in FIGURE_CAPTIONS.items():
        lines.append(f"### `{stem}`")
        lines.append(textwrap.fill(caption, width=96))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_manifest(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    generated_files: Sequence[str],
    caption_notes: Path,
    summary: pd.DataFrame,
    episodes: pd.DataFrame,
) -> Path:
    payload = {
        "schema_version": 1,
        "purpose": "isolated_mm_risk_sweep_readability_plots",
        "style_intent": [
            "larger labels for thesis subfigure scaling",
            "decoded legends and action groups",
            "explicit low-activity regime cues",
            "axis scales chosen for large dynamic ranges",
            "caption suggestions generated alongside plots",
        ],
        "inputs": {
            "summary_csv": str(args.summary_csv),
            "action_csv": str(args.action_csv),
            "bootstrap_ci_csv": str(args.bootstrap_ci_csv),
            "episode_csv": str(args.episode_csv),
            "combo": args.combo,
        },
        "rho_order": list(RHO_ORDER),
        "episodes_per_rho": {
            str(label): int(count)
            for label, count in episodes.groupby("rho_label").size().reindex(RHO_ORDER).items()
        },
        "generated_files": list(generated_files),
        "caption_notes": str(caption_notes),
        "data_checks": {
            "summary_rows": int(len(summary)),
            "episode_rows": int(len(episodes)),
            "rho0_q2_mean": float(summary.loc[summary["rho_label"] == "rho0", "mean_squared_inventory_mean"].iloc[0]),
            "rho0p25_q2_mean": float(summary.loc[summary["rho_label"] == "rho0p25", "mean_squared_inventory_mean"].iloc[0]),
            "rho0p5_no_trade_rate": float(summary.loc[summary["rho_label"] == "rho0p5", "no_trade_rate_mm_mean"].iloc[0]),
        },
    }
    path = out_dir / "plot_manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    configure_style()
    summary = load_summary(args.summary_csv, args.bootstrap_ci_csv)
    actions = load_actions(args.action_csv)
    episodes = load_final_pv_episode_values(args.episode_csv, args.combo)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []
    generated_files.extend(plot_rhomm_vs_q2(summary, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_risk_return_frontier(summary, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_activity_collapse(summary, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_action_distribution(actions, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_final_pv_distribution(episodes, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_drawdown_vs_rho(summary, args.out_dir, args.formats, args.dpi))

    caption_notes = write_caption_notes(args.out_dir)
    manifest = write_manifest(
        args.out_dir,
        args=args,
        generated_files=generated_files,
        caption_notes=caption_notes,
        summary=summary,
        episodes=episodes,
    )
    print(f"Wrote {len(generated_files)} figure files to {args.out_dir}")
    print(f"Wrote caption notes: {caption_notes}")
    print(f"Wrote manifest: {manifest}")


if __name__ == "__main__":
    main()
