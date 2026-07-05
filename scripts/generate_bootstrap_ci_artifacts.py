#!/usr/bin/env python3
"""
Generate bootstrap 95% confidence-interval artifacts for the risk sweeps.

Motivation (thesis feedback #3 / single-seed caveat)
----------------------------------------------------
The thesis reports one training seed per rho cell, so the natural notion of a
confidence interval -- dispersion across independent training runs -- is not
available. The defensible substitute used here is a *percentile bootstrap over
the per-episode held-out test metrics*: each rho cell already has ~4096 LL
(learned-MM vs learned-Execution) test episodes, and resampling those episodes
quantifies the sampling uncertainty of every reported episode mean. This does
NOT claim seed-level uncertainty; it quantifies test-set sampling uncertainty
only, and the accompanying limitation statement should say so.

Design contract: this script is *purely additive*. It reads the same per-episode
CSVs the existing thesis-plot scripts read and writes only NEW files under new
`bootstrap_ci/` subdirectories. It never overwrites the committed thesis plots,
the `thesis_plots/` summary CSVs, or `thesis/figures/*`.

Default inputs
--------------
    runs/mm_risk_sweep_all_test_24327065/results/mm_risk_sweep_all_test/
        mm_risk_sweep_all_test_episode_metrics.csv
    runs/exec_risk_sweep_all_test_24335903/results/exec_risk_sweep_all_test/
        exec_risk_sweep_all_test_episode_metrics.csv

Outputs
-------
    results/MM_risk_sweep/bootstrap_ci/
        mm_risk_sweep_bootstrap_ci.csv
        mm_risk_test_summary_ci.tex          # drop-in CI-augmented main table
        mm_q2_vs_rho_ci.{png,pdf}            # priority: sharp Q^2 transition
        mm_activity_collapse_ci.{png,pdf}    # priority: activity transition
    results/EX_risk_sweep/bootstrap_ci/
        exec_risk_sweep_bootstrap_ci.csv
        exec_risk_sweep_ll_ci.tex            # drop-in CI-augmented main table
        exec_rhoex_vs_remaining_risk_ci.{png,pdf}
        exec_rhoex_vs_slippage_ci.{png,pdf}
    results/CI_bootstrap_manifest.json       # method, seed, B, inputs, outputs

The bootstrap is fully deterministic given `--seed` and `--bootstrap`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "jaxmarl_hft_matplotlib"),
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


# --------------------------------------------------------------------------- #
# Sweep definitions (must match the existing thesis-plot scripts exactly)
# --------------------------------------------------------------------------- #

MM_INPUT_CSV = Path(
    "runs/mm_risk_sweep_all_test_24327065/results/mm_risk_sweep_all_test/"
    "mm_risk_sweep_all_test_episode_metrics.csv"
)
EX_INPUT_CSV = Path(
    "runs/exec_risk_sweep_all_test_24335903/results/exec_risk_sweep_all_test/"
    "exec_risk_sweep_all_test_episode_metrics.csv"
)
MM_OUT_DIR = Path("results/MM_risk_sweep/bootstrap_ci")
EX_OUT_DIR = Path("results/EX_risk_sweep/bootstrap_ci")
MANIFEST_PATH = Path("results/CI_bootstrap_manifest.json")

MM_RHO = {
    "rho0": 0.0,
    "rho0p1": 0.1,
    "rho0p25": 0.25,
    "rho0p5": 0.5,
    "rho0p75": 0.75,
    "rho1": 1.0,
    "rho2": 2.0,
    "rho4": 4.0,
}
EX_RHO = {
    "rho0": 0.0,
    "rho0p25": 0.25,
    "rho0p5": 0.5,
    "rho0p75": 0.75,
    "rho1": 1.0,
    "rho2": 2.0,
    "rho4": 4.0,
}

# metric key -> (per-episode column, human label, format kind)
#   kind "raw"  -> value shown as-is with 2 decimals
#   kind "pct"  -> value multiplied by 100 and shown as a percentage
MM_METRICS = [
    ("final_portfolio_value", "final_portfolio_value", "raw"),
    ("mean_squared_inventory", "mean_squared_inventory", "raw"),
    ("mean_abs_inventory", "mean_abs_inventory", "raw"),
    ("max_abs_inventory", "max_abs_inventory", "raw"),
    ("no_trade_rate_mm", "no_trade_rate_mm", "pct"),
    ("order_submission_rate_mm", "order_submission_rate_mm", "pct"),
    ("mean_market_share", "mean_market_share", "pct"),
    ("max_drawdown_portfolio_value", "max_drawdown_portfolio_value", "raw"),
]
EX_METRICS = [
    ("mean_squared_remaining_qty", "mean_squared_remaining_qty", "raw"),
    ("final_quant_left_before_terminal", "final_quant_left_before_terminal", "raw"),
    ("completion_rate", "completion_rate", "pct"),
    ("completion_step", "completion_step", "raw"),
    ("sum_slippage", "sum_slippage", "raw"),
    ("terminal_doom_quant", "terminal_doom_quant", "raw"),
    ("sum_reward_ex", "sum_reward_ex", "raw"),
]

# Headline paired contrasts (base, comparison) tested per sweep. Episodes are
# paired by env_index, so these are paired-difference bootstraps.
MM_CONTRASTS = [("rho0", "rho0p25"), ("rho0p25", "rho0p5"), ("rho0", "rho4")]
MM_CONTRAST_METRICS = [
    "final_portfolio_value",
    "mean_squared_inventory",
    "max_drawdown_portfolio_value",
    "no_trade_rate_mm",
]
EX_CONTRASTS = [("rho0", "rho1"), ("rho0", "rho4"), ("rho2", "rho4")]
EX_CONTRAST_METRICS = [
    "mean_squared_remaining_qty",
    "sum_slippage",
    "final_quant_left_before_terminal",
    "completion_step",
]

COLORS = {
    "blue": "#2563EB",
    "orange": "#D97706",
    "green": "#059669",
    "purple": "#C026D3",
    "gray": "#64748B",
    "light_gray": "#CBD5E1",
    "very_light_gray": "#F1F5F9",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "spine": "#334155",
    "zero": "#94A3B8",
}


# --------------------------------------------------------------------------- #
# Bootstrap core
# --------------------------------------------------------------------------- #

def bootstrap_ci_mean(
    values: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
    chunk: int = 500,
) -> tuple[float, float, float, float]:
    """Percentile bootstrap CI for the mean of ``values``.

    Returns (mean, ci_low, ci_high, boot_se) where boot_se is the standard
    deviation of the bootstrap distribution of the mean. Memory is bounded by
    resampling in chunks of ``chunk`` bootstrap replicates at a time.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    n = v.size
    mean = float(v.mean()) if n else float("nan")
    if n <= 1:
        return mean, mean, mean, 0.0

    means = np.empty(n_boot, dtype=np.float64)
    filled = 0
    while filled < n_boot:
        b = min(chunk, n_boot - filled)
        idx = rng.integers(0, n, size=(b, n))
        means[filled : filled + b] = v[idx].mean(axis=1)
        filled += b

    lo = float(np.percentile(means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    boot_se = float(means.std(ddof=1))
    return mean, lo, hi, boot_se


def paired_contrast_table(
    df: pd.DataFrame,
    *,
    contrasts: list[tuple[str, str]],
    metrics: list[str],
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Paired bootstrap CIs for mean differences between rho cells.

    Episodes are paired by ``env_index`` (each rho cell is evaluated on the
    identical set of test episode windows), so contrasting per-episode
    differences removes the shared episode-level variance and is the correct
    test for claims of the form "cell B is worse/better than cell A".
    Pairs where either side is NaN (e.g. completion_step for episodes that
    never complete) are dropped, and the retained pair count is reported.
    """
    rows: list[dict] = []
    for base, comp in contrasts:
        a_part = df[df["rho_label"] == base].set_index("env_index").sort_index()
        b_part = df[df["rho_label"] == comp].set_index("env_index").sort_index()
        for name, part in ((base, a_part), (comp, b_part)):
            if part.index.duplicated().any():
                raise ValueError(f"Duplicate env_index values in {name}")
        if not a_part.index.equals(b_part.index):
            raise ValueError(f"env_index sets differ between {base} and {comp}")
        for metric in metrics:
            a = pd.to_numeric(a_part[metric], errors="coerce").to_numpy(np.float64)
            b = pd.to_numeric(b_part[metric], errors="coerce").to_numpy(np.float64)
            keep = ~(np.isnan(a) | np.isnan(b))
            d = (b - a)[keep]
            mean, lo, hi, _se = bootstrap_ci_mean(d, n_boot=n_boot, rng=rng)
            rows.append(
                {
                    "base": base,
                    "comparison": comp,
                    "metric": metric,
                    "n_pairs": int(d.size),
                    "n_dropped_nan_pairs": int((~keep).sum()),
                    "mean_diff": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "excludes_zero": bool(lo > 0 or hi < 0),
                }
            )
    return pd.DataFrame(rows)


def analytic_ci95_halfwidth(values: np.ndarray) -> float:
    """Normal-approximation half-width, matching the existing scripts' ``ci95``."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if v.size <= 1:
        return 0.0
    return float(1.96 * v.std(ddof=1) / math.sqrt(v.size))


# --------------------------------------------------------------------------- #
# Table / dataframe assembly
# --------------------------------------------------------------------------- #

def load_ll_episodes(
    csv_path: Path,
    rho_order: Sequence[str],
    metrics: list[tuple[str, str, str]],
) -> pd.DataFrame:
    """Load only the columns needed, keeping memory well under the login-node
    cgroup limit (the full CSVs are ~130 MB x ~90 columns each)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input episode CSV not found: {csv_path}")
    usecols = ["restore_run", "combo", "env_index"] + [
        col for _key, col, _kind in metrics
    ]
    df = pd.read_csv(csv_path, usecols=usecols)
    df = df[df["combo"].astype(str).str.upper() == "LL"].copy()
    df["rho_label"] = df["restore_run"].astype(str)
    df = df[df["rho_label"].isin(rho_order)].copy()
    missing = [r for r in rho_order if r not in set(df["rho_label"])]
    if missing:
        raise ValueError(f"{csv_path.name}: missing rho labels {missing}")
    return df


def build_ci_table(
    df: pd.DataFrame,
    *,
    rho_map: dict[str, float],
    metrics: list[tuple[str, str, str]],
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rho_order = list(rho_map.keys())
    rows: list[dict] = []
    for label in rho_order:
        part = df[df["rho_label"] == label]
        row: dict[str, float | int | str] = {
            "rho_label": label,
            "rho_multiplier": rho_map[label],
            "episodes": int(len(part)),
        }
        for key, col, _kind in metrics:
            values = pd.to_numeric(part[col], errors="coerce").to_numpy()
            mean, lo, hi, boot_se = bootstrap_ci_mean(
                values, n_boot=n_boot, rng=rng
            )
            row[f"{key}_mean"] = mean
            row[f"{key}_ci_low"] = lo
            row[f"{key}_ci_high"] = hi
            row[f"{key}_ci_halfwidth"] = (hi - lo) / 2.0
            row[f"{key}_boot_se"] = boot_se
            row[f"{key}_analytic_ci95"] = analytic_ci95_halfwidth(values)
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(value: float, kind: str) -> str:
    if kind == "pct":
        return f"{value * 100.0:.2f}"
    return f"{value:.2f}"


def _cell(mean: float, lo: float, hi: float, kind: str) -> str:
    """A stacked LaTeX cell: point estimate over its bracketed 95% CI."""
    suffix = r"\%" if kind == "pct" else ""
    m = _fmt(mean, kind)
    l = _fmt(lo, kind)
    h = _fmt(hi, kind)
    return (
        r"\shortstack{$" + m + suffix + r"$\\[-1pt]"
        r"{\scriptsize $[" + l + suffix + r",\," + h + suffix + r"]$}}"
    )


def render_latex_table(
    table: pd.DataFrame,
    *,
    rho_map: dict[str, float],
    columns: list[tuple[str, str, str]],
    caption: str,
    label: str,
    col_spec: str,
) -> str:
    """Render a drop-in CI-augmented table environment.

    ``columns`` is a list of (metric_key, header_latex, kind). The first column
    is always the rho multiplier.
    """
    keyed = table.set_index("rho_label")
    headers = " &\n        ".join(["Multiplier"] + [h for _k, h, _kind in columns])
    lines = [
        r"% Auto-generated by scripts/generate_bootstrap_ci_artifacts.py -- do not edit by hand.",
        r"% Drop-in CI-augmented replacement. Requires only core LaTeX (\shortstack).",
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \small",
        r"    \setlength{\tabcolsep}{4pt}",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        f"    \\begin{{tabular}}{{{col_spec}}}",
        r"        \toprule",
        f"        {headers} \\\\",
        r"        \midrule",
    ]
    for label_key in rho_map:
        mult = f"\\({rho_map[label_key]:.2f}\\)"
        cells = [mult]
        for key, _h, kind in columns:
            cells.append(
                _cell(
                    float(keyed.loc[label_key, f"{key}_mean"]),
                    float(keyed.loc[label_key, f"{key}_ci_low"]),
                    float(keyed.loc[label_key, f"{key}_ci_high"]),
                    kind,
                )
            )
        lines.append("        " + " & ".join(cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #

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


def _setup_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.margins(x=0.03)
    ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.85)


def _rho_ticks(ax: plt.Axes, rho_map: dict[str, float]) -> None:
    labels = [f"{v:g}" for v in rho_map.values()]
    ax.set_xticks(np.arange(len(rho_map)))
    ax.set_xticklabels(labels)


def _save(fig: plt.Figure, out_dir: Path, stem: str, formats: Sequence[str], dpi: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        written.append(str(path))
    plt.close(fig)
    return written


def plot_line_with_ci(
    table: pd.DataFrame,
    *,
    rho_map: dict[str, float],
    metric: str,
    color: str,
    title: str,
    xlabel: str,
    ylabel: str,
    out_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
    ci_label: str = "95% bootstrap CI",
    shade_from: float | None = 2.5,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = np.arange(len(table), dtype=float)
    y = table[f"{metric}_mean"].to_numpy(dtype=float)
    lo = table[f"{metric}_ci_low"].to_numpy(dtype=float)
    hi = table[f"{metric}_ci_high"].to_numpy(dtype=float)

    if shade_from is not None:
        ax.axvspan(shade_from, len(table) - 0.5, color=COLORS["very_light_gray"], alpha=0.75, zorder=0)
        ax.axvline(shade_from, linestyle="--", linewidth=0.95, color=COLORS["gray"], alpha=0.8)

    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0, label=ci_label)
    ax.plot(
        x, y,
        marker="o", color=color, markerfacecolor="white",
        markeredgewidth=1.8, markersize=5.5, linewidth=2.0,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _rho_ticks(ax, rho_map)
    _setup_axis(ax)
    ax.legend(loc="best", handlelength=1.4)
    fig.tight_layout()
    return _save(fig, out_dir, stem, formats, dpi)


def plot_mm_activity_collapse_ci(
    table: pd.DataFrame,
    *,
    rho_map: dict[str, float],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    """Activity-collapse figure WITH bootstrap CI bands (the existing fig3 has none)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = np.arange(len(table), dtype=float)
    series = [
        ("no_trade_rate_mm", "No-trade rate", COLORS["orange"], "o"),
        ("order_submission_rate_mm", "Order submission rate", COLORS["blue"], "s"),
        ("mean_market_share", "Market share", COLORS["green"], "^"),
    ]
    ax.axvspan(2.5, len(table) - 0.5, color=COLORS["very_light_gray"], alpha=0.75, zorder=0)
    for col, label, color, marker in series:
        y = table[f"{col}_mean"].to_numpy(dtype=float)
        lo = table[f"{col}_ci_low"].to_numpy(dtype=float)
        hi = table[f"{col}_ci_high"].to_numpy(dtype=float)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(
            x, y, marker=marker, markerfacecolor="white", markeredgewidth=1.6,
            markersize=5.3, linewidth=1.9, color=color, label=label,
        )
    ax.axvline(2.5, linestyle="--", linewidth=0.95, color=COLORS["gray"], alpha=0.75)
    ax.set_ylim(-0.03, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_title("Trading activity collapses beyond $0.25\\rho^*$ (95% bootstrap CI)")
    ax.set_xlabel("$\\rho_{MM}$ multiplier")
    ax.set_ylabel("Rate / share")
    _rho_ticks(ax, rho_map)
    _setup_axis(ax)
    ax.legend(loc="center right", handlelength=1.6)
    fig.tight_layout()
    return _save(fig, out_dir, "mm_activity_collapse_ci", formats, dpi)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mm-csv", type=Path, default=MM_INPUT_CSV)
    p.add_argument("--ex-csv", type=Path, default=EX_INPUT_CSV)
    p.add_argument("--mm-out-dir", type=Path, default=MM_OUT_DIR)
    p.add_argument("--ex-out-dir", type=Path, default=EX_OUT_DIR)
    p.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples (default 10000).")
    p.add_argument("--seed", type=int, default=20240703, help="Bootstrap RNG seed.")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def print_agreement(name: str, table: pd.DataFrame, metrics: list[tuple[str, str, str]]) -> None:
    print(f"\n[{name}] bootstrap vs analytic CI half-width (should agree closely):")
    for key, _col, _kind in metrics[:4]:
        boot = table[f"{key}_ci_halfwidth"].to_numpy(dtype=float)
        anal = table[f"{key}_analytic_ci95"].to_numpy(dtype=float)
        max_rel = float(np.nanmax(np.abs(boot - anal) / np.where(anal == 0, np.nan, anal)))
        print(f"    {key:36s} max relative diff = {max_rel * 100:5.1f}%")


def main() -> None:
    args = parse_args()
    configure_style()

    rng = np.random.default_rng(args.seed)

    # ---------------- MM ----------------
    mm_df = load_ll_episodes(args.mm_csv, list(MM_RHO.keys()), MM_METRICS)
    mm_table = build_ci_table(
        mm_df, rho_map=MM_RHO, metrics=MM_METRICS, n_boot=args.bootstrap, rng=rng
    )
    args.mm_out_dir.mkdir(parents=True, exist_ok=True)
    mm_csv_out = args.mm_out_dir / "mm_risk_sweep_bootstrap_ci.csv"
    mm_table.to_csv(mm_csv_out, index=False)

    mm_tex = render_latex_table(
        mm_table,
        rho_map=MM_RHO,
        columns=[
            ("final_portfolio_value", r"Final \(PV\)", "raw"),
            ("mean_squared_inventory", r"Mean \(Q^2\)", "raw"),
            ("mean_abs_inventory", r"Mean \(|Q|\)", "raw"),
            ("max_abs_inventory", r"Max \(|Q|\)", "raw"),
            ("no_trade_rate_mm", "No-trade rate", "pct"),
            ("mean_market_share", "Market share", "pct"),
        ],
        caption=(
            r"Learned--learned test results for the market-maker risk sweep, with "
            r"95\% percentile-bootstrap confidence intervals (in brackets) over the "
            r"4096 held-out test episodes per cell (\(B=10^4\) resamples). The "
            r"multiplier column reports \(\rho_{\mathrm{MM}}/\rho_{\mathrm{MM}}^\star\). "
            r"Intervals reflect test-set sampling uncertainty for a single training "
            r"seed, not seed-level variability."
        ),
        label="tab:mm_risk_test_summary_ci",
        col_spec="lrrrrrr",
    )
    mm_tex_out = args.mm_out_dir / "mm_risk_test_summary_ci.tex"
    mm_tex_out.write_text(mm_tex, encoding="utf-8")

    mm_files = [str(mm_csv_out), str(mm_tex_out)]
    mm_files += plot_line_with_ci(
        mm_table, rho_map=MM_RHO, metric="mean_squared_inventory",
        color=COLORS["blue"],
        title="Inventory exposure falls as $\\rho_{MM}$ increases (95% bootstrap CI)",
        xlabel="$\\rho_{MM}$ multiplier", ylabel="Mean $Q^2$",
        out_dir=args.mm_out_dir, stem="mm_q2_vs_rho_ci",
        formats=args.formats, dpi=args.dpi,
    )
    mm_files += plot_mm_activity_collapse_ci(
        mm_table, rho_map=MM_RHO, out_dir=args.mm_out_dir,
        formats=args.formats, dpi=args.dpi,
    )
    print(f"[MM] wrote {mm_csv_out}")
    print(f"[MM] wrote {mm_tex_out}")
    print_agreement("MM", mm_table, MM_METRICS)

    # ---------------- EX ----------------
    ex_df = load_ll_episodes(args.ex_csv, list(EX_RHO.keys()), EX_METRICS)
    ex_table = build_ci_table(
        ex_df, rho_map=EX_RHO, metrics=EX_METRICS, n_boot=args.bootstrap, rng=rng
    )
    args.ex_out_dir.mkdir(parents=True, exist_ok=True)
    ex_csv_out = args.ex_out_dir / "exec_risk_sweep_bootstrap_ci.csv"
    ex_table.to_csv(ex_csv_out, index=False)

    ex_tex = render_latex_table(
        ex_table,
        rho_map=EX_RHO,
        columns=[
            ("mean_squared_remaining_qty", r"Mean \(X^2\)", "raw"),
            ("final_quant_left_before_terminal", r"Final \(X_T\)", "raw"),
            ("completion_rate", "Completion", "pct"),
            ("completion_step", "Completion step", "raw"),
            ("sum_slippage", "Sum slippage", "raw"),
        ],
        caption=(
            r"Learned--learned test results for the execution-risk sweep, with "
            r"95\% percentile-bootstrap confidence intervals (in brackets) over the "
            r"4096 held-out test episodes per cell (\(B=10^4\) resamples). The "
            r"multiplier column reports \(\rho_{\mathrm{EX}}/\rho_{\mathrm{EX}}^\star\). "
            r"Intervals reflect test-set sampling uncertainty for a single training "
            r"seed, not seed-level variability."
        ),
        label="tab:exec_risk_sweep_ll_ci",
        col_spec="rrrrr",
    )
    # EX table has no leading label column beyond multiplier; fix col_spec width.
    ex_tex = ex_tex.replace(r"\begin{tabular}{rrrrr}", r"\begin{tabular}{rrrrrr}")
    ex_tex_out = args.ex_out_dir / "exec_risk_sweep_ll_ci.tex"
    ex_tex_out.write_text(ex_tex, encoding="utf-8")

    ex_files = [str(ex_csv_out), str(ex_tex_out)]
    ex_files += plot_line_with_ci(
        ex_table, rho_map=EX_RHO, metric="mean_squared_remaining_qty",
        color=COLORS["blue"],
        title="$\\rho_{EX}$ reduces remaining-position risk (95% bootstrap CI)",
        xlabel="$\\rho_{EX}$ multiplier",
        ylabel="Mean per-step squared remaining quantity",
        out_dir=args.ex_out_dir, stem="exec_rhoex_vs_remaining_risk_ci",
        formats=args.formats, dpi=args.dpi, shade_from=None,
    )
    ex_files += plot_line_with_ci(
        ex_table, rho_map=EX_RHO, metric="sum_slippage",
        color=COLORS["orange"],
        title="$\\rho_{EX}$ versus execution cost (95% bootstrap CI)",
        xlabel="$\\rho_{EX}$ multiplier", ylabel="Mean summed slippage",
        out_dir=args.ex_out_dir, stem="exec_rhoex_vs_slippage_ci",
        formats=args.formats, dpi=args.dpi, shade_from=None,
    )
    print(f"[EX] wrote {ex_csv_out}")
    print(f"[EX] wrote {ex_tex_out}")
    print_agreement("EX", ex_table, EX_METRICS)

    # ---------------- paired contrasts ----------------
    # Separate RNG stream so the marginal-CI outputs above are unaffected by
    # adding or reordering contrasts.
    contrast_rng = np.random.default_rng(args.seed + 1)
    mm_contrasts = paired_contrast_table(
        mm_df, contrasts=MM_CONTRASTS, metrics=MM_CONTRAST_METRICS,
        n_boot=args.bootstrap, rng=contrast_rng,
    )
    mm_contrast_out = args.mm_out_dir / "mm_paired_contrasts.csv"
    mm_contrasts.to_csv(mm_contrast_out, index=False)
    mm_files.append(str(mm_contrast_out))

    ex_contrasts = paired_contrast_table(
        ex_df, contrasts=EX_CONTRASTS, metrics=EX_CONTRAST_METRICS,
        n_boot=args.bootstrap, rng=contrast_rng,
    )
    ex_contrast_out = args.ex_out_dir / "exec_paired_contrasts.csv"
    ex_contrasts.to_csv(ex_contrast_out, index=False)
    ex_files.append(str(ex_contrast_out))

    print("\nPaired contrasts (mean diff [95% CI], * = excludes zero):")
    for name, table in (("MM", mm_contrasts), ("EX", ex_contrasts)):
        for _, r in table.iterrows():
            star = "*" if r["excludes_zero"] else " "
            print(
                f"  [{name}] {r['comparison']:8s} - {r['base']:8s} "
                f"{r['metric']:34s} {r['mean_diff']:12.3f} "
                f"[{r['ci_low']:12.3f}, {r['ci_high']:12.3f}] {star}"
            )

    # ---------------- manifest ----------------
    manifest = {
        "purpose": "bootstrap_ci_artifacts",
        "method": "percentile bootstrap of the per-episode mean (LL combo, held-out test)",
        "interpretation": (
            "Quantifies test-set sampling uncertainty for a single training seed. "
            "Does NOT quantify seed-level (training) variability."
        ),
        "bootstrap_resamples": args.bootstrap,
        "seed": args.seed,
        "confidence_level": 0.95,
        "inputs": {"mm_csv": str(args.mm_csv), "ex_csv": str(args.ex_csv)},
        "episodes_per_rho": {"mm": 4096, "ex": 4096},
        "paired_contrasts": {
            "method": (
                "percentile bootstrap of the mean per-episode difference, "
                "pairing episodes by env_index; NaN pairs dropped "
                "(e.g. completion_step for never-completed episodes)"
            ),
            "seed": args.seed + 1,
            "mm": [list(c) for c in MM_CONTRASTS],
            "ex": [list(c) for c in EX_CONTRASTS],
        },
        "outputs": {"mm": mm_files, "ex": ex_files},
        "additive_guarantee": (
            "Only new files under bootstrap_ci/ are written; no existing thesis "
            "plots, thesis_plots summary CSVs, or thesis/figures/* are modified."
        ),
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"\nWrote manifest: {MANIFEST_PATH}")
    print(f"MM artifacts: {len(mm_files)} files -> {args.mm_out_dir}")
    print(f"EX artifacts: {len(ex_files)} files -> {args.ex_out_dir}")


if __name__ == "__main__":
    main()
