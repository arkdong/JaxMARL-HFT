#!/usr/bin/env python3
"""
Generate readability-focused execution-risk-sweep figures in an isolated path.

Counterpart of `scripts/generate_mm_risk_sweep_readable_plots.py` for the
execution sweep. It consumes the bootstrap-CI summary written by
`scripts/generate_bootstrap_ci_artifacts.py` plus the raw episode CSV (for the
paired slippage contrasts), and writes a modernized figure set and caption
notes under:

    results/EX_risk_sweep/readable_thesis_plots/

Figures
-------
01_rhoex_vs_remaining_risk_readable   mean squared remaining quantity with the
                                      95% bootstrap CI band (readable version of
                                      bootstrap_ci/exec_rhoex_vs_remaining_risk_ci)
02_slippage_paired_contrast_readable  paired per-episode slippage differences
                                      vs rho_EX = 0 with 95% paired bootstrap
                                      CIs -- the statistically correct visual
                                      for the "cost change is not significant"
                                      claim (replaces the flat marginal-band
                                      slippage line as a thesis figure)
03_rhoex_vs_slippage_level_readable   readable version of the marginal slippage
                                      level plot; generated for completeness but
                                      NOT recommended for inclusion (see
                                      caption_suggestions.md)
04_exec_risk_return_frontier_readable readable frontier: every point labelled,
                                      one colour, decoded whiskers, x in 10^3
05_completion_step_readable           completion-step violins with completion
                                      rates -- replaces the informative half of
                                      thesis_plots/06 at readable size
06_price_action_mix_readable          price-placement mix, single panel, stack
                                      ordered by aggressiveness (dark = more
                                      aggressive) -- replaces the left half of
                                      thesis_plots/05
07_qty_multiplier_mix_readable        quantity-multiplier mix; generated for
                                      completeness but NOT recommended (the
                                      chapter never discusses it)

The paired bootstrap is deterministic given `--seed`. This script never
modifies the existing thesis_plots/ or bootstrap_ci/ outputs.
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


DEFAULT_BOOTSTRAP_CI_CSV = Path("results/EX_risk_sweep/bootstrap_ci/exec_risk_sweep_bootstrap_ci.csv")
DEFAULT_ACTION_CSV = Path("results/EX_risk_sweep/thesis_plots/action_distribution_summary.csv")
DEFAULT_EPISODE_CSV = Path(
    "runs/exec_risk_sweep_all_test_24335903/results/exec_risk_sweep_all_test/"
    "exec_risk_sweep_all_test_episode_metrics.csv"
)
DEFAULT_OUT_DIR = Path("results/EX_risk_sweep/readable_thesis_plots")

RHO_ORDER = ("rho0", "rho0p25", "rho0p5", "rho0p75", "rho1", "rho2", "rho4")
RHO_MULTIPLIERS = {
    "rho0": 0.0,
    "rho0p25": 0.25,
    "rho0p5": 0.5,
    "rho0p75": 0.75,
    "rho1": 1.0,
    "rho2": 2.0,
    "rho4": 4.0,
}
RHO_TICK_LABELS = {
    "rho0": "0",
    "rho0p25": "0.25",
    "rho0p5": "0.5",
    "rho0p75": "0.75",
    "rho1": "1",
    "rho2": "2",
    "rho4": "4",
}

COLORS = {
    "blue": "#2563EB",
    "blue_light": "#BFDBFE",
    "orange": "#D97706",
    "orange_light": "#FED7AA",
    "green": "#059669",
    "gray": "#64748B",
    "slate": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "spine": "#334155",
    "band": "#F1F5F9",
    "zero": "#94A3B8",
}

AXIS_RHO_LABEL = r"$\rho_{\mathrm{EX}}/\rho_{\mathrm{EX}}^*$"
# One size for both panels of the thesis side-by-side figure, so the
# subfigures align when included at equal widths.
PANEL_SIZE = (5.0, 3.8)
# The frontier is included standalone at 0.78\linewidth, so it gets more canvas.
FRONTIER_SIZE = (6.4, 4.2)

# Price-placement buckets ordered by aggressiveness (most aggressive first);
# a single blue ramp encodes that ordering (darker = more aggressive).
PRICE_BUCKETS = [
    ("far_touch", "Far-touch", "#1E3A8A"),
    ("mid", "Mid-price", "#2563EB"),
    ("near_touch", "Near-touch", "#60A5FA"),
    ("passive_price", "Passive", "#BFDBFE"),
    ("no_trade", "No trade", "#CBD5E1"),
]
QTY_BUCKETS = [
    ("multiplier_5x", "5x order size", "#9A3412"),
    ("multiplier_2x", "2x order size", "#EA580C"),
    ("multiplier_1x", "1x order size", "#FDBA74"),
    ("multiplier_no_trade", "No trade", "#CBD5E1"),
]


FIGURE_CAPTIONS = {
    "01_rhoex_vs_remaining_risk_readable": (
        "Mean episode-average squared remaining quantity (thousands of "
        "shares^2) by execution risk multiplier, learned--learned held-out "
        "test episodes (4096 per coefficient). The band is the 95% bootstrap "
        "confidence interval of the mean; it is barely wider than the line, "
        "so the decline is not sampling noise. The largest coefficient "
        r"4\rho_{\mathrm{EX}}^*" " cuts remaining-position risk by about 59% "
        "relative to " r"\rho_{\mathrm{EX}}=0" "."
    ),
    "02_slippage_paired_contrast_readable": (
        "Change in mean episode slippage relative to " r"\rho_{\mathrm{EX}}=0"
        " (ticks x shares; more negative means costlier execution). Each "
        "point is the mean per-episode difference over the 4096 paired test "
        "episodes, with 95% paired-bootstrap confidence intervals. Every "
        "interval contains zero: the execution-cost change accompanying the "
        "risk reduction cannot be statistically separated from zero."
    ),
    "03_rhoex_vs_slippage_level_readable": (
        "Mean episode slippage level (ticks x shares) by execution risk "
        "multiplier with the 95% bootstrap confidence interval of the mean. "
        "The band reflects episode-level dispersion shared by all "
        "coefficients; for comparisons between coefficients the paired "
        "contrast figure is the appropriate visual."
    ),
    "04_exec_risk_return_frontier_readable": (
        "Execution risk-cost frontier on the held-out test period. Each point "
        "is one risk coefficient, labelled with its multiplier "
        r"\rho_{\mathrm{EX}}/\rho_{\mathrm{EX}}^*" "; whiskers show the 95% "
        "bootstrap confidence interval of each mean (the horizontal whiskers "
        "are narrower than the markers). Moving right-to-left, risk falls by "
        "about 59% while the vertical differences stay far inside the "
        "whiskers; more negative slippage means costlier execution."
    ),
    "05_completion_step_readable": (
        "Distribution of the per-episode completion step (of 64 decision "
        "steps) over completed episodes, by execution risk multiplier. "
        "Violins show the full distribution; boxes span the interquartile "
        "range with the median marked; the percentage above each violin is "
        "the completion rate over all 4096 episodes. Higher "
        r"\rho_{\mathrm{EX}}" " completes earlier and more reliably."
    ),
    "06_price_action_mix_readable": (
        "Price-placement mix of execution actions by risk multiplier. "
        "Segments are stacked in order of aggressiveness (darker = more "
        "aggressive; grey = no trade), with shares of 8% or more labelled. "
        "Higher " r"\rho_{\mathrm{EX}}" " shifts the mix away from passive "
        "placements toward mid-price and far-touch placements while the "
        "no-trade share stays below 5%."
    ),
    "07_qty_multiplier_mix_readable": (
        "Order-size multiplier mix of execution actions by risk multiplier. "
        "Generated for completeness; the chapter narrative does not use it."
    ),
}


PLOT_ANALYSIS_NOTES = [
    "The bootstrap_ci figures use ~9-point text on a 6.8-inch canvas but are "
    "included as 0.48-linewidth subfigures, so labels shrink to roughly "
    "6 points in the compiled thesis; the replacements use a 5-inch panel "
    "with 10-12.5-point text, matching the MM readable set.",
    "In the remaining-risk plot the 95% CI band is narrower than the plotted "
    "line, yet the legend shows only a large CI swatch; the replacement "
    "decodes both the mean line and the band and states on the figure that "
    "the band is barely visible.",
    "The marginal slippage band answers the wrong question: the thesis claim "
    "is a paired episode-level comparison between coefficients, and the "
    "shared episode-level dispersion in the marginal band (~ +/-190) "
    "overstates that comparison uncertainty by roughly a factor of four. The "
    "new paired-contrast panel plots the per-episode differences vs rho_EX=0 "
    "with paired bootstrap CIs, which is the statistically correct visual "
    "for the 'not significant' statement.",
    "Titles baked conclusions and repeated '(95% bootstrap CI)'; thesis "
    "figures carry that information in the caption, so the replacements use "
    "short neutral titles.",
    "Axis labels lacked units, the rho/rho* notation used by the tables, and "
    "the slippage sign convention; the replacements state all three.",
    "Recommendation: include 01 and 02 as the two panels of the "
    "exec-risk-components figure; do not include 03 (its message is carried "
    "better by 02, and the level at rho_EX=0 is already in the main table "
    "and the frontier figure).",
    "The original frontier used seven categorical colours that carry no "
    "meaning, labelled only four of the seven points, had no legend, and left "
    "the x axis in raw shares^2 without units; the replacement uses one "
    "colour, labels every point, decodes the whiskers in a legend, and "
    "rescales the axis to 10^3 shares^2.",
    "thesis_plots/06 packed two panels into a half-width subfigure and its "
    "bar panel plotted two identical series (final unfinished quantity and "
    "terminal doom quantity coincide by construction); the readable "
    "replacement keeps only the informative completion-step violins and "
    "moves the terminal-quantity numbers to the table/text, where they "
    "already appear.",
    "thesis_plots/05 also packed two panels into a half-width slot and "
    "re-used the same colours with different meanings in each panel (purple "
    "was Passive on the left and 5x order size on the right); the "
    "replacement keeps the price-placement panel the text actually "
    "discusses, orders the stack by aggressiveness with a single blue ramp, "
    "and labels segment shares directly on the bars. The quantity-multiplier "
    "panel (07) is generated separately but not recommended, since the "
    "chapter never discusses it.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate isolated readability-focused execution-risk-sweep figures.",
    )
    parser.add_argument("--bootstrap-ci-csv", type=Path, default=DEFAULT_BOOTSTRAP_CI_CSV)
    parser.add_argument("--action-csv", type=Path, default=DEFAULT_ACTION_CSV)
    parser.add_argument("--episode-csv", type=Path, default=DEFAULT_EPISODE_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--combo", default="LL")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20240703)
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


def rho_tick_labels(labels: Sequence[str]) -> list[str]:
    return [RHO_TICK_LABELS.get(label, label) for label in labels]


def ordered_by_rho(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rho_label"] = out["rho_label"].astype(str)
    missing = [label for label in RHO_ORDER if label not in set(out["rho_label"])]
    if missing:
        raise ValueError(f"Missing rho labels: {missing}")
    order = {label: idx for idx, label in enumerate(RHO_ORDER)}
    out = out[out["rho_label"].isin(RHO_ORDER)].copy()
    out["rho_position"] = out["rho_label"].map(order).astype(int)
    out["rho_multiplier"] = out["rho_label"].map(RHO_MULTIPLIERS).astype(float)
    return out.sort_values("rho_position").reset_index(drop=True)


def load_ci_table(bootstrap_ci_csv: Path) -> pd.DataFrame:
    require_file(bootstrap_ci_csv)
    table = ordered_by_rho(pd.read_csv(bootstrap_ci_csv))
    needed = [
        "mean_squared_remaining_qty_mean",
        "mean_squared_remaining_qty_ci_low",
        "mean_squared_remaining_qty_ci_high",
        "sum_slippage_mean",
        "sum_slippage_ci_low",
        "sum_slippage_ci_high",
        "completion_rate_mean",
    ]
    missing = [col for col in needed if col not in table.columns]
    if missing:
        raise ValueError(f"{bootstrap_ci_csv} is missing columns: {missing}")
    return table


def load_actions(action_csv: Path) -> pd.DataFrame:
    require_file(action_csv)
    actions = ordered_by_rho(pd.read_csv(action_csv))
    needed = [key for key, _label, _color in PRICE_BUCKETS + QTY_BUCKETS]
    missing = [col for col in needed if col not in actions.columns]
    if missing:
        raise ValueError(f"{action_csv} is missing action buckets: {missing}")
    return actions


def load_completion_steps(episode_csv: Path, combo: str) -> dict[str, np.ndarray]:
    """Per-rho completion steps of completed episodes (NaN = never completed)."""
    require_file(episode_csv)
    usecols = ["restore_run", "combo", "completion_step"]
    episodes = pd.read_csv(episode_csv, usecols=usecols)
    episodes = episodes[
        (episodes["combo"].astype(str).str.upper() == combo.upper())
        & (episodes["restore_run"].astype(str).isin(RHO_ORDER))
    ]
    out: dict[str, np.ndarray] = {}
    for label in RHO_ORDER:
        steps = pd.to_numeric(
            episodes.loc[episodes["restore_run"] == label, "completion_step"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        completed = steps[~np.isnan(steps)]
        if completed.size == 0:
            raise ValueError(f"No completed episodes for {label}")
        out[label] = completed
    return out


def load_paired_slippage(episode_csv: Path, combo: str) -> pd.DataFrame:
    """Per-episode slippage pivoted to one column per rho cell, paired by env_index."""
    require_file(episode_csv)
    usecols = ["restore_run", "combo", "env_index", "sum_slippage"]
    episodes = pd.read_csv(episode_csv, usecols=usecols)
    episodes = episodes[
        (episodes["combo"].astype(str).str.upper() == combo.upper())
        & (episodes["restore_run"].astype(str).isin(RHO_ORDER))
    ].copy()
    if episodes.empty:
        raise ValueError(f"No episode slippage values found for combo={combo!r}")
    wide = episodes.pivot(index="env_index", columns="restore_run", values="sum_slippage")
    missing = [label for label in RHO_ORDER if label not in wide.columns]
    if missing:
        raise ValueError(f"Missing rho cells in episode CSV: {missing}")
    if wide[list(RHO_ORDER)].isna().any().any():
        raise ValueError("Episode pairing by env_index is incomplete (NaNs after pivot)")
    return wide


def bootstrap_ci_mean(
    values: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
    chunk: int = 500,
) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    n = v.size
    mean = float(v.mean())
    means = np.empty(n_boot, dtype=np.float64)
    filled = 0
    while filled < n_boot:
        b = min(chunk, n_boot - filled)
        idx = rng.integers(0, n, size=(b, n))
        means[filled : filled + b] = v[idx].mean(axis=1)
        filled += b
    lo = float(np.percentile(means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return mean, lo, hi


def paired_slippage_contrasts(
    wide: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Paired bootstrap CI of the mean slippage difference vs rho_EX = 0.

    Each contrast uses its own seeded RNG stream so adding or reordering
    contrasts leaves the others unchanged.
    """
    base = wide["rho0"].to_numpy(dtype=np.float64)
    rows: list[dict] = []
    for position, label in enumerate(RHO_ORDER[1:], start=1):
        diffs = wide[label].to_numpy(dtype=np.float64) - base
        rng = np.random.default_rng([seed, position])
        mean, lo, hi = bootstrap_ci_mean(diffs, n_boot=n_boot, rng=rng)
        rows.append(
            {
                "rho_label": label,
                "rho_multiplier": RHO_MULTIPLIERS[label],
                "n_pairs": int(diffs.size),
                "mean_diff": mean,
                "ci_low": lo,
                "ci_high": hi,
                "excludes_zero": bool(lo > 0 or hi < 0),
            }
        )
    return pd.DataFrame(rows)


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


def setup_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.margins(x=0.04)
    ax.tick_params(axis="both", length=3.8, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.9)


def plot_remaining_risk(
    table: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = table["rho_position"].to_numpy(dtype=float)
    scale = 1e-3  # thousands of shares^2
    y = table["mean_squared_remaining_qty_mean"].to_numpy(dtype=float) * scale
    lo = table["mean_squared_remaining_qty_ci_low"].to_numpy(dtype=float) * scale
    hi = table["mean_squared_remaining_qty_ci_high"].to_numpy(dtype=float) * scale

    ax.fill_between(x, lo, hi, color=COLORS["blue_light"], alpha=0.85, linewidth=0)
    ax.plot(
        x, y,
        color=COLORS["blue"], linewidth=2.0,
        marker="o", markersize=6.0, markerfacecolor="white", markeredgewidth=1.7,
        zorder=3,
    )

    reduction = 1.0 - y[-1] / y[0]
    ax.annotate(
        f"−{reduction * 100:.0f}% vs $\\rho_{{\\mathrm{{EX}}}}=0$",
        (x[-1], y[-1]),
        xytext=(-14, -12),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9.6,
        color=COLORS["slate"],
    )

    ax.set_ylim(0, max(hi) * 1.12)
    ax.set_title("Remaining-position risk")
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Mean squared remaining qty\n($\\times 10^3$ shares$^2$)")
    ax.set_xticks(np.arange(len(RHO_ORDER)))
    ax.set_xticklabels(rho_tick_labels(RHO_ORDER))
    setup_axis(ax)

    handles = [
        Line2D(
            [], [], color=COLORS["blue"], linewidth=2.0,
            marker="o", markersize=6.0, markerfacecolor="white", markeredgewidth=1.7,
            label="Test-set mean (4096 episodes)",
        ),
        Patch(
            facecolor=COLORS["blue_light"], alpha=0.85,
            label="95% bootstrap CI (≈ ±1% of mean)",
        ),
    ]
    ax.legend(handles=handles, loc="lower left", handlelength=1.6)
    fig.tight_layout()
    return save_figure(fig, out_dir, "01_rhoex_vs_remaining_risk_readable", formats, dpi)


def plot_slippage_paired_contrast(
    contrasts: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = np.arange(1, len(RHO_ORDER), dtype=float)
    y = contrasts["mean_diff"].to_numpy(dtype=float)
    lo = contrasts["ci_low"].to_numpy(dtype=float)
    hi = contrasts["ci_high"].to_numpy(dtype=float)

    ax.axhline(0.0, color=COLORS["zero"], linewidth=1.2, linestyle="--", zorder=1)
    ax.errorbar(
        x, y,
        yerr=np.vstack([y - lo, hi - y]),
        fmt="o",
        color=COLORS["orange"],
        ecolor=COLORS["orange"],
        elinewidth=1.8,
        capsize=4.5,
        capthick=1.8,
        markersize=6.5,
        markerfacecolor="white",
        markeredgewidth=1.8,
        zorder=3,
    )

    ax.annotate(
        "all intervals include 0",
        (x[len(x) // 2], 0.0),
        xytext=(0, 60),
        textcoords="offset points",
        ha="center",
        fontsize=9.6,
        color=COLORS["muted"],
    )

    ax.set_title("Execution-cost change vs $\\rho_{\\mathrm{EX}}=0$")
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel(
        "$\\Delta$ mean episode slippage\n(ticks $\\times$ shares; $\\downarrow$ = costlier)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(rho_tick_labels(RHO_ORDER[1:]))
    setup_axis(ax)

    handles = [
        Line2D(
            [], [], color=COLORS["orange"], linewidth=0,
            marker="o", markersize=6.5, markerfacecolor="white", markeredgewidth=1.8,
            label="Mean paired difference",
        ),
        Line2D([], [], color=COLORS["orange"], linewidth=1.8, label="95% paired bootstrap CI"),
    ]
    ax.legend(handles=handles, loc="lower left", handlelength=1.6)
    fig.tight_layout()
    return save_figure(fig, out_dir, "02_slippage_paired_contrast_readable", formats, dpi)


def plot_slippage_level(
    table: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = table["rho_position"].to_numpy(dtype=float)
    y = table["sum_slippage_mean"].to_numpy(dtype=float)
    lo = table["sum_slippage_ci_low"].to_numpy(dtype=float)
    hi = table["sum_slippage_ci_high"].to_numpy(dtype=float)

    ax.fill_between(x, lo, hi, color=COLORS["orange_light"], alpha=0.55, linewidth=0)
    ax.plot(
        x, y,
        color=COLORS["orange"], linewidth=2.0,
        marker="o", markersize=6.0, markerfacecolor="white", markeredgewidth=1.7,
        zorder=3,
    )

    ax.set_title("Execution-cost level")
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel(
        "Mean episode slippage\n(ticks $\\times$ shares; $\\downarrow$ = costlier)"
    )
    ax.set_xticks(np.arange(len(RHO_ORDER)))
    ax.set_xticklabels(rho_tick_labels(RHO_ORDER))
    setup_axis(ax)

    handles = [
        Line2D(
            [], [], color=COLORS["orange"], linewidth=2.0,
            marker="o", markersize=6.0, markerfacecolor="white", markeredgewidth=1.7,
            label="Test-set mean (4096 episodes)",
        ),
        Patch(
            facecolor=COLORS["orange_light"], alpha=0.55,
            label="95% bootstrap CI of the mean",
        ),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=1.6)
    fig.tight_layout()
    return save_figure(fig, out_dir, "03_rhoex_vs_slippage_level_readable", formats, dpi)


def plot_frontier(
    table: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=FRONTIER_SIZE)
    scale = 1e-3
    x = table["mean_squared_remaining_qty_mean"].to_numpy(dtype=float) * scale
    xlo = table["mean_squared_remaining_qty_ci_low"].to_numpy(dtype=float) * scale
    xhi = table["mean_squared_remaining_qty_ci_high"].to_numpy(dtype=float) * scale
    y = table["sum_slippage_mean"].to_numpy(dtype=float)
    ylo = table["sum_slippage_ci_low"].to_numpy(dtype=float)
    yhi = table["sum_slippage_ci_high"].to_numpy(dtype=float)

    ax.plot(x, y, color=COLORS["grid"], linewidth=1.4, zorder=1)
    ax.errorbar(
        x, y,
        xerr=np.vstack([x - xlo, xhi - x]),
        yerr=np.vstack([y - ylo, yhi - y]),
        fmt="none",
        ecolor=COLORS["gray"],
        elinewidth=1.1,
        capsize=3.2,
        capthick=1.1,
        alpha=0.75,
        zorder=2,
    )
    ax.scatter(
        x, y,
        s=72, color=COLORS["blue"], edgecolor="white", linewidth=1.2, zorder=3,
    )

    # Per-point label offsets chosen so the tightly clustered middle
    # coefficients (0.5-2) do not collide; white boxes keep the labels
    # readable where they cross whisker lines.
    offsets = {
        "rho0": (-10, 10, "right"),
        "rho0p25": (0, 12, "center"),
        "rho0p5": (0, 12, "center"),
        "rho0p75": (6, -16, "left"),
        "rho1": (-6, 10, "right"),
        "rho2": (-6, -16, "right"),
        "rho4": (10, 8, "left"),
    }
    for label, px, py in zip(table["rho_label"], x, y):
        dx, dy, ha = offsets[label]
        ax.annotate(
            RHO_TICK_LABELS[label],
            (px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="bottom" if dy >= 0 else "top",
            fontsize=10.4,
            fontweight="semibold",
            color=COLORS["slate"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=4,
        )

    arrow_y = float(yhi.max()) + 30.0
    ax.annotate(
        "",
        xy=(x[-1], arrow_y),
        xytext=(x[0], arrow_y),
        arrowprops=dict(arrowstyle="->", color=COLORS["muted"], linewidth=1.1),
    )
    ax.annotate(
        "stronger risk aversion",
        ((x[0] + x[-1]) / 2.0, arrow_y),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        fontsize=9.6,
        color=COLORS["muted"],
    )
    ax.set_ylim(float(ylo.min()) - 70.0, arrow_y + 45.0)

    ax.set_title("Execution risk–cost frontier")
    ax.set_xlabel("Mean squared remaining quantity ($\\times 10^3$ shares$^2$)")
    ax.set_ylabel(
        "Mean episode slippage\n(ticks $\\times$ shares; $\\downarrow$ = costlier)"
    )
    setup_axis(ax)

    handles = [
        Line2D(
            [], [], color=COLORS["blue"], linewidth=0,
            marker="o", markersize=8.0, markeredgecolor="white",
            label="Test-set mean, labelled by $\\rho_{\\mathrm{EX}}/\\rho_{\\mathrm{EX}}^*$",
        ),
        Line2D(
            [], [], color=COLORS["gray"], linewidth=1.1,
            label="95% bootstrap CI (both axes)",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", handlelength=1.6)
    fig.tight_layout()
    return save_figure(fig, out_dir, "04_exec_risk_return_frontier_readable", formats, dpi)


def plot_completion_steps(
    steps: dict[str, np.ndarray],
    table: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    positions = np.arange(len(RHO_ORDER), dtype=float)
    data = [steps[label] for label in RHO_ORDER]

    parts = ax.violinplot(
        data, positions=positions, widths=0.82,
        showextrema=False, showmedians=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor(COLORS["blue_light"])
        body.set_edgecolor("none")
        body.set_alpha(0.75)

    box = ax.boxplot(
        data, positions=positions, widths=0.22,
        showfliers=False, patch_artist=True,
        medianprops=dict(color=COLORS["orange"], linewidth=1.8),
        boxprops=dict(facecolor="white", edgecolor=COLORS["spine"], linewidth=1.0),
        whiskerprops=dict(color=COLORS["spine"], linewidth=1.0),
        capprops=dict(color=COLORS["spine"], linewidth=1.0),
    )
    del box  # styling applied in-place

    ax.axhline(64, color=COLORS["zero"], linewidth=1.1, linestyle="--", zorder=1)
    ax.annotate(
        "episode end (64 steps)",
        (positions[0] - 0.35, 64),
        xytext=(0, -10),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=9.0,
        color=COLORS["muted"],
    )

    rates = table.set_index("rho_label")["completion_rate_mean"]
    for pos, label in zip(positions, RHO_ORDER):
        ax.annotate(
            f"{rates[label] * 100:.1f}%",
            (pos, 71.5),
            ha="center",
            va="top",
            fontsize=9.4,
            color=COLORS["muted"],
        )
    ax.annotate(
        "completion rate",
        (positions[0] - 0.55, 77.5),
        ha="left",
        va="top",
        fontsize=9.0,
        color=COLORS["muted"],
    )

    ax.set_ylim(0, 78)
    ax.set_title("Completion timing")
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Completion step (completed episodes)")
    ax.set_xticks(positions)
    ax.set_xticklabels(rho_tick_labels(RHO_ORDER))
    setup_axis(ax)

    handles = [
        Patch(facecolor=COLORS["blue_light"], alpha=0.75, label="Distribution (violin)"),
        Patch(facecolor="white", edgecolor=COLORS["spine"], label="Interquartile range"),
        Line2D([], [], color=COLORS["orange"], linewidth=1.8, label="Median"),
    ]
    ax.legend(handles=handles, loc="lower left", handlelength=1.4, ncols=1)
    fig.tight_layout()
    return save_figure(fig, out_dir, "05_completion_step_readable", formats, dpi)


def plot_action_mix(
    actions: pd.DataFrame,
    buckets: list[tuple[str, str, str]],
    *,
    title: str,
    stem: str,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    label_threshold: float = 0.08,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    positions = np.arange(len(RHO_ORDER), dtype=float)
    last = len(RHO_ORDER) - 1
    light_colors = ("#BFDBFE", "#CBD5E1", "#FDBA74")

    # Stack from most aggressive (bottom, darkest) to no-trade (top, grey).
    bottom = np.zeros(len(RHO_ORDER))
    direct_labels: list[tuple[str, str, float]] = []
    for key, label, color in buckets:
        values = actions[key].to_numpy(dtype=float)
        ax.bar(
            positions, values, bottom=bottom, width=0.68,
            color=color, edgecolor="white", linewidth=0.7,
        )
        light = color in light_colors
        for pos, value, base in zip(positions, values, bottom):
            if value >= label_threshold:
                ax.annotate(
                    f"{value * 100:.0f}%",
                    (pos, base + value / 2.0),
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color=COLORS["slate"] if light else "white",
                )
        direct_labels.append((label, color, float(bottom[last] + values[last] / 2.0)))
        bottom += values

    # Direct category labels beside the last bar instead of an outside legend,
    # so the saved canvas matches the completion panel and the title stays
    # centred over the axes.
    for label, color, mid in direct_labels:
        ax.annotate(
            label,
            (last + 0.44, mid),
            ha="left",
            va="center",
            fontsize=9.4,
            fontweight="semibold",
            color=COLORS["muted"] if color in light_colors else color,
        )

    ax.set_xlim(-0.55, last + 2.25)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title)
    ax.set_xlabel(AXIS_RHO_LABEL)
    ax.set_ylabel("Share of execution actions")
    ax.set_xticks(positions)
    ax.set_xticklabels(rho_tick_labels(RHO_ORDER))
    setup_axis(ax)
    fig.tight_layout()
    return save_figure(fig, out_dir, stem, formats, dpi)


def write_caption_notes(out_dir: Path) -> Path:
    lines = ["# Readable execution-risk-sweep figures", ""]
    lines.append("## What was unclear in the bootstrap_ci figures")
    lines.append("")
    for note in PLOT_ANALYSIS_NOTES:
        lines.extend(textwrap.wrap(f"- {note}", width=96, subsequent_indent="  "))
    lines.append("")
    lines.append("## Suggested captions")
    lines.append("")
    for stem, caption in FIGURE_CAPTIONS.items():
        lines.append(f"### {stem}")
        lines.append("")
        lines.extend(textwrap.wrap(caption, width=96))
        lines.append("")
    path = out_dir / "caption_suggestions.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    configure_style()

    table = load_ci_table(args.bootstrap_ci_csv)
    actions = load_actions(args.action_csv)
    wide = load_paired_slippage(args.episode_csv, args.combo)
    steps = load_completion_steps(args.episode_csv, args.combo)
    contrasts = paired_slippage_contrasts(wide, n_boot=args.bootstrap, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    contrasts_out = args.out_dir / "slippage_paired_contrasts_vs_rho0.csv"
    contrasts.to_csv(contrasts_out, index=False)

    written: list[str] = [str(contrasts_out)]
    written += plot_remaining_risk(table, args.out_dir, args.formats, args.dpi)
    written += plot_slippage_paired_contrast(contrasts, args.out_dir, args.formats, args.dpi)
    written += plot_slippage_level(table, args.out_dir, args.formats, args.dpi)
    written += plot_frontier(table, args.out_dir, args.formats, args.dpi)
    written += plot_completion_steps(steps, table, args.out_dir, args.formats, args.dpi)
    written += plot_action_mix(
        actions, PRICE_BUCKETS,
        title="Price placement of execution actions",
        stem="06_price_action_mix_readable",
        out_dir=args.out_dir, formats=args.formats, dpi=args.dpi,
    )
    written += plot_action_mix(
        actions, QTY_BUCKETS,
        title="Order-size multiplier of execution actions",
        stem="07_qty_multiplier_mix_readable",
        out_dir=args.out_dir, formats=args.formats, dpi=args.dpi,
    )
    caption_path = write_caption_notes(args.out_dir)
    written.append(str(caption_path))

    manifest = {
        "purpose": "readable execution-risk-sweep thesis figures",
        "inputs": {
            "bootstrap_ci_csv": str(args.bootstrap_ci_csv),
            "action_csv": str(args.action_csv),
            "episode_csv": str(args.episode_csv),
            "combo": args.combo,
        },
        "paired_contrast": {
            "method": (
                "percentile bootstrap of the mean per-episode slippage difference "
                "vs rho0, pairing episodes by env_index; one RNG stream per contrast"
            ),
            "bootstrap_resamples": args.bootstrap,
            "seed": args.seed,
        },
        "recommended_for_thesis": [
            "01_rhoex_vs_remaining_risk_readable.pdf",
            "02_slippage_paired_contrast_readable.pdf",
            "04_exec_risk_return_frontier_readable.pdf",
            "05_completion_step_readable.pdf",
            "06_price_action_mix_readable.pdf",
        ],
        "not_recommended": [
            "03_rhoex_vs_slippage_level_readable.pdf",
            "07_qty_multiplier_mix_readable.pdf",
        ],
        "outputs": written,
    }
    manifest_path = args.out_dir / "plot_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print("Paired slippage contrasts vs rho0 (mean [95% CI], * = excludes zero):")
    for _, row in contrasts.iterrows():
        star = "*" if row["excludes_zero"] else " "
        print(
            f"  {row['rho_multiplier']:>5.2f}x  {row['mean_diff']:9.2f} "
            f"[{row['ci_low']:9.2f}, {row['ci_high']:9.2f}] {star}"
        )
    for path in written + [str(manifest_path)]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
