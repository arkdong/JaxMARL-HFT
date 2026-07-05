#!/usr/bin/env python3
"""
Generate readability-focused Almgren-Chriss baseline figures.

This script intentionally does not import or modify
`classical_models/ac_model/scripts/generate_ac_thesis_plots.py` (and does not
need the `ac_benchmark` package: the deterministic sinh schedule is recomputed
directly). It consumes the existing AC test artifacts and writes a modernized
figure set (matching the MM/EX `readable_thesis_plots` style) plus caption
notes under:

    results/AC/readable_thesis_plots/

Inputs:
    results/AC/ac_test_policy_summary.csv                    per-policy means + bootstrap CIs
    results/AC/thesis_plots/ac_paired_delta_slippage.csv     paired deltas vs TWAP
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
from matplotlib.ticker import FuncFormatter  # noqa: E402


DEFAULT_SUMMARY_CSV = Path("results/AC/ac_test_policy_summary.csv")
DEFAULT_PAIRED_CSV = Path("results/AC/thesis_plots/ac_paired_delta_slippage.csv")
DEFAULT_OUT_DIR = Path("results/AC/readable_thesis_plots")

AC_RISK_ORDER = (0.0, 0.25, 0.5, 1.0)
TASK_SIZE = 600
N_STEPS = 64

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
RISK_COLORS = {
    0.0: COLORS["blue"],
    0.25: COLORS["green"],
    0.5: COLORS["orange"],
    1.0: COLORS["purple"],
}

PANEL_SIZE = (5.0, 3.8)


FIGURE_CAPTIONS = {
    "01_ac_risk_cost_frontier_readable": (
        "AC risk-cost frontier on the 8,419 held-out test execution episodes. "
        "Each point is one AC schedule, labelled directly with the normalized "
        "risk-aversion level and the schedule parameter "
        r"\kappa T" "; risk 0 is the linear TWAP baseline (square marker). "
        "Whiskers are 95% bootstrap confidence intervals of mean slippage over "
        "episodes; the squared-remaining-quantity axis has no interval because "
        "the schedules are deterministic. Front-loading cuts timing risk by a "
        "factor of about 5.6 but raises mean slippage from 1.37 to 1.59 ticks "
        "per share."
    ),
    "02_ac_remaining_trajectory_readable": (
        "Deterministic AC remaining-quantity schedules for the 600-share, "
        "64-step execution task. Higher risk aversion front-loads the sinh "
        "schedule; the marker on each curve is the point at which half of the "
        "parent order has been executed, which moves from step 32 under TWAP "
        "to step 6 at the highest risk setting."
    ),
    "03_ac_paired_delta_readable": (
        "Paired slippage difference of each front-loaded AC schedule against "
        "TWAP on the same 8,419 test episodes. Positive values mean costlier "
        "execution. Whiskers are 95% paired bootstrap confidence intervals; "
        "only the most aggressive schedule (kappa T = 8) is significantly "
        "costlier than TWAP (filled marker), while the two milder schedules "
        "have intervals containing zero (open markers)."
    ),
}


PLOT_ANALYSIS_NOTES = [
    "The original frontier labels points only with `0, 0.25, 0.5, 1` and never decodes them (normalized AC risk level, kappa*T, or that 0 is TWAP); the replacement labels each point with both and marks TWAP with a distinct square marker.",
    "The original error bars are unexplained on the figure; the replacement states they are 95% bootstrap CIs of mean slippage over the 8,419 episodes, and drops the meaningless x-interval (the schedule is deterministic).",
    "The x axis used six-digit tick labels without units; the replacement uses thousands formatting and states shares^2.",
    "Per-point rainbow colours carried no decodable meaning on the frontier; a single colour with direct labels replaces them.",
    "The trajectory panel was structurally sound; the replacement aligns it with the shared readable style, adds units, and marks the half-completion step on each curve, which quantifies front-loading directly on the figure.",
    "The paired-delta-vs-TWAP figure is added (mirroring the EX sweep's paired-contrast figure) because the AC section's statistical claim -- only kappa T = 8 is significantly costlier than TWAP -- was previously text-only.",
    "The slippage-distribution and episode-QC plots from the original set remain excluded: the dispersion numbers are quoted in the text and the QC panel is a sanity check, not a result.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate isolated readability-focused AC baseline figures.",
    )
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--paired-csv", type=Path, default=DEFAULT_PAIRED_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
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


def thousands(value: float, _pos: int | None = None) -> str:
    if value == 0:
        return "0"
    return f"{value / 1000.0:.0f}k"


def load_summary(summary_csv: Path) -> pd.DataFrame:
    require_file(summary_csv)
    summary = pd.read_csv(summary_csv)
    missing = [r for r in AC_RISK_ORDER if r not in set(summary["risk_aversion"])]
    if missing:
        raise ValueError(f"Missing AC risk levels in summary: {missing}")
    summary = summary[summary["risk_aversion"].isin(AC_RISK_ORDER)].copy()
    return summary.sort_values("risk_aversion").reset_index(drop=True)


def load_paired(paired_csv: Path) -> pd.DataFrame:
    require_file(paired_csv)
    paired = pd.read_csv(paired_csv)
    required = {"compare_risk_aversion", "compare_kappa_T", "n_pairs", "mean_delta_slippage_ticks_per_share", "ci95_lo", "ci95_hi"}
    missing = required - set(paired.columns)
    if missing:
        raise ValueError(f"{paired_csv} is missing columns: {sorted(missing)}")
    return paired.sort_values("compare_risk_aversion").reset_index(drop=True)


def risk_point_label(risk: float, kappa_t: float) -> str:
    if risk == 0.0:
        return "TWAP (risk 0)"
    kappa_txt = f"{kappa_t:.0f}"
    return f"risk {risk:g} ($\\kappa T={kappa_txt}$)"


def ac_remaining_curve(kappa_t: float, n_steps: int = N_STEPS, x0: float = TASK_SIZE) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, n_steps, 400)
    if kappa_t == 0.0:
        remaining = x0 * (1.0 - t / n_steps)
    else:
        kappa = kappa_t / n_steps
        remaining = x0 * np.sinh(kappa * (n_steps - t)) / np.sinh(kappa_t)
    return t, remaining


def half_completion_step(kappa_t: float, n_steps: int = N_STEPS) -> float:
    """Step at which the analytic schedule crosses half the parent order."""
    if kappa_t == 0.0:
        return n_steps / 2.0
    kappa = kappa_t / n_steps
    return n_steps - np.arcsinh(0.5 * np.sinh(kappa_t)) / kappa


def plot_risk_cost_frontier(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = summary["avg_sq_remaining_mean"].to_numpy(dtype=float)
    y = summary["slippage_ticks_per_share_mean"].to_numpy(dtype=float)
    lo = summary["slippage_ticks_per_share_ci95_lo"].to_numpy(dtype=float)
    hi = summary["slippage_ticks_per_share_ci95_hi"].to_numpy(dtype=float)
    risks = summary["risk_aversion"].to_numpy(dtype=float)
    kappas = summary["kappa_T"].to_numpy(dtype=float)

    ax.errorbar(
        x,
        y,
        yerr=np.vstack([y - lo, hi - y]),
        fmt="none",
        ecolor=COLORS["gray"],
        elinewidth=1.3,
        capsize=3.4,
        capthick=1.3,
        alpha=0.85,
        zorder=2,
    )
    ax.plot(x, y, color=COLORS["gray"], linewidth=1.15, alpha=0.55, zorder=2)

    twap = risks == 0.0
    ax.scatter(
        x[twap],
        y[twap],
        s=62,
        marker="s",
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
        label="TWAP baseline (risk 0, linear)",
    )
    ax.scatter(
        x[~twap],
        y[~twap],
        s=58,
        marker="o",
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
        label="Front-loaded AC ($\\kappa T>0$)",
    )

    offsets = {0.0: (-12, -16), 0.25: (2, 12), 0.5: (8, 8), 1.0: (10, -2)}
    for xi, yi, risk, kappa_t in zip(x, y, risks, kappas):
        dx, dy = offsets[float(risk)]
        ax.annotate(
            risk_point_label(float(risk), float(kappa_t)),
            (xi, yi),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            color=COLORS["slate"],
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
        )

    ax.set_xlim(5000, 125000)
    ax.xaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_title("AC frontier: timing risk trades against cost", pad=8)
    ax.set_xlabel("Mean squared remaining quantity\n" + r"$\overline{x_t^2}$ (shares$^2$, thousands)")
    ax.set_ylabel("Mean slippage (ticks per share)")
    setup_axis(ax, xgrid=True)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        Line2D([0], [0], color=COLORS["gray"], linewidth=1.3, label="95% bootstrap CI (8,419 episodes)")
    )
    labels.append("95% bootstrap CI (8,419 episodes)")
    ax.legend(handles, labels, loc="lower left", borderpad=0.55, handlelength=1.3)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "01_ac_risk_cost_frontier_readable", formats, dpi)


def plot_remaining_trajectories(
    summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)

    for _, row in summary.iterrows():
        risk = float(row["risk_aversion"])
        kappa_t = float(row["kappa_T"])
        t, remaining = ac_remaining_curve(kappa_t)
        color = RISK_COLORS[risk]
        if risk == 0.0:
            label = "TWAP — AC risk 0 (linear)"
        else:
            label = f"AC risk {risk:g} ($\\kappa T={kappa_t:.0f}$)"
        ax.plot(t, remaining, color=color, linewidth=2.3, label=label, zorder=3)

        t_half = half_completion_step(kappa_t)
        ax.scatter(
            [t_half],
            [TASK_SIZE / 2.0],
            s=44,
            marker="o",
            color=color,
            edgecolor="white",
            linewidth=1.1,
            zorder=4,
        )

    ax.axhline(TASK_SIZE / 2.0, color=COLORS["zero"], linestyle=":", linewidth=1.0, zorder=1)
    ax.annotate(
        "markers: half of parent\norder executed",
        (40.5, TASK_SIZE / 2.0),
        xytext=(0, 8),
        textcoords="offset points",
        fontsize=8.8,
        color=COLORS["muted"],
        ha="center",
    )

    ax.set_xlim(0, N_STEPS)
    ax.set_ylim(0, TASK_SIZE * 1.04)
    ax.set_title("Risk aversion front-loads the AC schedule", pad=8)
    ax.set_xlabel(f"Decision step $t$ (of {N_STEPS})")
    ax.set_ylabel("Remaining quantity $x_t$ (shares)")
    setup_axis(ax, xgrid=True)
    ax.legend(loc="upper right", borderpad=0.55, handlelength=1.6)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "02_ac_remaining_trajectory_readable", formats, dpi)


def plot_paired_delta(
    paired: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = np.arange(len(paired), dtype=float)
    y = paired["mean_delta_slippage_ticks_per_share"].to_numpy(dtype=float)
    lo = paired["ci95_lo"].to_numpy(dtype=float)
    hi = paired["ci95_hi"].to_numpy(dtype=float)
    significant = (lo > 0.0) | (hi < 0.0)

    ax.axhline(0.0, color=COLORS["zero"], linewidth=1.2, linestyle="--", zorder=1)
    ax.errorbar(
        x,
        y,
        yerr=np.vstack([y - lo, hi - y]),
        fmt="none",
        ecolor=COLORS["orange"],
        elinewidth=1.8,
        capsize=4.5,
        capthick=1.8,
        zorder=2,
    )
    for xi, yi, sig in zip(x, y, significant):
        ax.plot(
            [xi],
            [yi],
            marker="o",
            markersize=7.0,
            markerfacecolor=COLORS["orange"] if sig else "white",
            markeredgecolor=COLORS["orange"],
            markeredgewidth=1.8,
            zorder=3,
        )

    for xi, hi_i, sig in zip(x, hi, significant):
        ax.annotate(
            "CI excludes 0" if sig else "CI includes 0",
            (xi, hi_i),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            color=COLORS["slate"] if sig else COLORS["muted"],
        )

    tick_labels = [
        f"risk {float(r):g}\n($\\kappa T={float(k):.0f}$)"
        for r, k in zip(paired["compare_risk_aversion"], paired["compare_kappa_T"])
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(-0.5, len(paired) - 0.5)
    ax.set_ylim(min(lo.min() * 1.35, -0.08), hi.max() * 1.35)

    n_pairs = int(paired["n_pairs"].iloc[0])
    ax.set_title("Only the most aggressive schedule is costlier", pad=8)
    ax.set_xlabel(f"AC schedule (vs TWAP on the same {n_pairs:,} episodes)")
    ax.set_ylabel(
        "$\\Delta$ mean slippage vs TWAP\n(ticks per share; $\\uparrow$ = costlier)"
    )
    setup_axis(ax)

    handles = [
        Line2D(
            [], [], color=COLORS["orange"], linewidth=0,
            marker="o", markersize=7.0, markerfacecolor=COLORS["orange"], markeredgewidth=1.8,
            label="Significant at 95%",
        ),
        Line2D(
            [], [], color=COLORS["orange"], linewidth=0,
            marker="o", markersize=7.0, markerfacecolor="white", markeredgewidth=1.8,
            label="Not significant",
        ),
        Line2D(
            [], [], color=COLORS["orange"], linewidth=1.8,
            label="95% paired bootstrap CI",
        ),
    ]
    ax.legend(handles=handles, loc="upper left", borderpad=0.55, handlelength=1.4)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "03_ac_paired_delta_readable", formats, dpi)


def write_caption_notes(out_dir: Path) -> Path:
    path = out_dir / "caption_suggestions.md"
    lines = [
        "# AC Baseline Figure Readability Notes",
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
    paired: pd.DataFrame,
) -> Path:
    payload = {
        "schema_version": 1,
        "purpose": "isolated_ac_baseline_readability_plots",
        "style_intent": [
            "shared style with MM/EX readable_thesis_plots",
            "TWAP and kappa*T decoded directly on every figure",
            "bootstrap confidence intervals identified on the figures",
            "half-completion markers quantify front-loading on the trajectories",
            "paired delta-vs-TWAP figure added to visualize the significance claim",
        ],
        "inputs": {
            "summary_csv": str(args.summary_csv),
            "paired_csv": str(args.paired_csv),
        },
        "ac_risk_order": list(AC_RISK_ORDER),
        "generated_files": list(generated_files),
        "caption_notes": str(caption_notes),
        "data_checks": {
            "n_episodes": int(summary["n_episodes"].iloc[0]),
            "twap_slippage_mean": float(
                summary.loc[summary["risk_aversion"] == 0.0, "slippage_ticks_per_share_mean"].iloc[0]
            ),
            "risk1_slippage_mean": float(
                summary.loc[summary["risk_aversion"] == 1.0, "slippage_ticks_per_share_mean"].iloc[0]
            ),
            "twap_avg_sq_remaining": float(
                summary.loc[summary["risk_aversion"] == 0.0, "avg_sq_remaining_mean"].iloc[0]
            ),
            "significant_deltas": [
                float(r)
                for r, lo_i, hi_i in zip(
                    paired["compare_risk_aversion"], paired["ci95_lo"], paired["ci95_hi"]
                )
                if lo_i > 0.0 or hi_i < 0.0
            ],
        },
    }
    path = out_dir / "plot_manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    configure_style()
    summary = load_summary(args.summary_csv)
    paired = load_paired(args.paired_csv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []
    generated_files.extend(plot_risk_cost_frontier(summary, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_remaining_trajectories(summary, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_paired_delta(paired, args.out_dir, args.formats, args.dpi))

    caption_notes = write_caption_notes(args.out_dir)
    manifest = write_manifest(
        args.out_dir,
        args=args,
        generated_files=generated_files,
        caption_notes=caption_notes,
        summary=summary,
        paired=paired,
    )
    print(f"Wrote {len(generated_files)} figure files to {args.out_dir}")
    print(f"Wrote caption notes: {caption_notes}")
    print(f"Wrote manifest: {manifest}")


if __name__ == "__main__":
    main()
