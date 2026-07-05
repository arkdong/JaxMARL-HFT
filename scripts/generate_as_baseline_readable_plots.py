#!/usr/bin/env python3
"""
Generate readability-focused Avellaneda-Stoikov baseline figures.

This script intentionally does not import or modify
`classical_models/as_model/script/generate_as_thesis_plots.py`. It consumes the
existing AS test artifacts and writes a modernized figure set (matching the
MM/EX `readable_thesis_plots` style) plus caption notes under:

    results/AS/readable_thesis_plots/

Inputs:
    results/AS/as_test_daily_metrics.csv   per-day per-variant means (24 test days)
    results/AS/as_test_summary.json        overall variant summaries + calibration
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
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402


DEFAULT_DAILY_CSV = Path("results/AS/as_test_daily_metrics.csv")
DEFAULT_SUMMARY_JSON = Path("results/AS/as_test_summary.json")
DEFAULT_OUT_DIR = Path("results/AS/readable_thesis_plots")

# symmetric_mm is numerically identical to risk0 (gamma = 0 removes the
# reservation-price shift), so the readable figures show a single merged point.
AS_RISK_ORDER = ("risk0", "risk0p25", "risk0p5", "risk1")
AS_RISK_MULTIPLIER = {
    "risk0": 0.0,
    "risk0p25": 0.25,
    "risk0p5": 0.5,
    "risk1": 1.0,
}
AS_TICK_LABELS = {
    "risk0": "0\n(symmetric)",
    "risk0p25": "0.25",
    "risk0p5": "0.5",
    "risk1": "1",
}
# Two-sided 97.5% Student-t quantile for 23 degrees of freedom (24 test days).
T_CRIT_23 = 2.0687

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

AXIS_GAMMA_LABEL = r"$\gamma_{\mathrm{AS}}/\hat{\gamma}_{\mathrm{AS}}$"
PANEL_SIZE = (5.0, 3.8)


FIGURE_CAPTIONS = {
    "01_as_risk_return_frontier_readable": (
        "AS risk-return frontier on the held-out AMZN test period. Each blue "
        "point is one AS risk-aversion multiple of the calibrated coefficient "
        r"\hat{\gamma}_{\mathrm{AS}}" ", labelled directly on the figure; the "
        r"\gamma_{\mathrm{AS}}=0" " point coincides exactly with the symmetric "
        "(no inventory-skew) quoting baseline, so the two are shown as a single "
        "merged marker. Whiskers are 95% Student-t confidence intervals of "
        "mean final portfolio value over the 24 test days; the reduction in "
        "mean squared inventory, although smaller than the day-to-day spread, "
        "holds on every one of the 24 days in the paired day-level comparison. "
        "The no-trade reference sits at the origin by construction. Increasing "
        "risk aversion moves the frontier left (less inventory risk) with no "
        "visible change in mean final portfolio value."
    ),
    "02_as_activity_fill_readable": (
        "AS activity diagnostics by risk multiple. Top: quote-submission rate "
        "per decision step, which stays at 100% for every AS variant. Bottom: "
        "realised fill rate per submitted quote on its own 0-1% axis, so the "
        "roughly 0.7% fill probability remains visible; whiskers are 95% "
        "Student-t confidence intervals over the 24 daily means. The AS "
        "benchmark is an always-active quoter that is only rarely executed "
        "under the replay fill model, unlike the high-rho learned policies "
        "that stop participating."
    ),
}


PLOT_ANALYSIS_NOTES = [
    "In the original frontier the `Symmetric MM` legend marker is invisible: gamma=0 AS is numerically identical to the symmetric baseline (mean Q^2 = 61.363 for both), so the two points coincide exactly. The readable figure merges them into one decoded point.",
    "The original frontier draws full-colour x and y whiskers for every variant, which cross into a hairball; the replacement keeps only the vertical PV CIs (decoded on the figure as day-level 95% CIs) because the horizontal day-level CIs overlap completely at identical PV, while the per-day paired Q^2 ordering is consistent on all 24 days and is stated in the caption instead.",
    "Rainbow per-point colours encode an ordinal gamma scale and force legend round-trips; direct point labels with the gamma multiple replace the legend.",
    "Axis labels lacked units; the replacement states shares^2 and USD per episode.",
    "The original activity chart puts ~0.7% fill-rate bars on a 0-100% axis, making the caption's central claim invisible; the replacement splits submission rate and fill rate into stacked panels with separate axes.",
    "The `no-trade` bar category collided with the No-trade strategy name, and the No-trade strategy column carried no information (0%/0%/100%); both are removed, with the no-trade reference kept only on the frontier.",
    "The per-step no-fill rate is redundant given the per-quote fill rate (two quotes per step imply a ~1.4% per-step trade rate) and is reported in the caption instead of as a third bar series.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate isolated readability-focused AS baseline figures.",
    )
    parser.add_argument("--daily-csv", type=Path, default=DEFAULT_DAILY_CSV)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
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


def load_daily(daily_csv: Path) -> pd.DataFrame:
    require_file(daily_csv)
    daily = pd.read_csv(daily_csv)
    daily = daily[daily["strategy_variant"].isin(AS_RISK_ORDER)].copy()
    missing = [v for v in AS_RISK_ORDER if v not in set(daily["strategy_variant"])]
    if missing:
        raise ValueError(f"Missing AS variants in daily metrics: {missing}")
    n_days = daily.groupby("strategy_variant")["date"].nunique()
    if n_days.nunique() != 1:
        raise ValueError(f"Uneven day counts per variant: {n_days.to_dict()}")
    return daily


def daily_stats(daily: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean and 95% t-CI halfwidth of the per-day means, per AS variant."""
    grouped = daily.groupby("strategy_variant")[column]
    stats = grouped.agg(["mean", "std", "count"]).reindex(AS_RISK_ORDER)
    stats["ci95"] = T_CRIT_23 * stats["std"] / np.sqrt(stats["count"])
    return stats


def load_summary(summary_json: Path) -> dict:
    require_file(summary_json)
    with summary_json.open() as fh:
        return json.load(fh)


def plot_risk_return_frontier(
    daily: pd.DataFrame,
    summary: dict,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    q2 = daily_stats(daily, "mean_avg_q2")
    pv = daily_stats(daily, "mean_final_pv")
    x = q2["mean"].to_numpy(dtype=float)
    y = pv["mean"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)

    ax.axhline(0.0, color=COLORS["zero"], linestyle=":", linewidth=1.0, zorder=1)

    # Only vertical (PV) CIs are drawn: the pooled day-level CIs on mean Q^2
    # overlap into an unreadable blob because all variants share the same PV,
    # while the per-day paired ordering of Q^2 is consistent on all 24 days
    # (stated in the caption instead).
    ax.errorbar(
        x,
        y,
        yerr=pv["ci95"].to_numpy(dtype=float),
        fmt="none",
        ecolor=COLORS["blue"],
        elinewidth=1.4,
        capsize=3.2,
        capthick=1.4,
        alpha=0.9,
        zorder=2,
    )
    ax.plot(x, y, color=COLORS["gray"], linewidth=1.1, alpha=0.55, zorder=2)
    ax.scatter(
        x,
        y,
        s=58,
        marker="o",
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
    )

    # No-trade diagnostic reference at the origin.
    ax.scatter(
        [0.0],
        [0.0],
        s=62,
        marker="D",
        color=COLORS["slate"],
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
    )
    ax.annotate(
        "no-trade\nreference",
        (0.0, 0.0),
        xytext=(8, -14),
        textcoords="offset points",
        va="top",
        fontsize=8.8,
        color=COLORS["muted"],
    )

    # Point labels sit below the lower CI caps in two staggered rows so the
    # tightly packed cluster stays readable.
    caps_low = y - pv["ci95"].to_numpy(dtype=float)
    row_a = caps_low.min() - 0.016
    row_b = caps_low.min() - 0.042
    point_labels = {
        "risk0": (r"$\gamma_{\mathrm{AS}}=0$ (symmetric)", row_b, "left", -1.0),
        "risk0p25": (r"$0.25\,\hat{\gamma}$", row_a, "center", 0.0),
        "risk0p5": (r"$0.5\,\hat{\gamma}$", row_b, "center", 0.0),
        "risk1": (r"$\hat{\gamma}$ (selected)", row_a, "right", 1.5),
    }
    for label, xi in zip(AS_RISK_ORDER, x):
        text, row_y, ha, dx = point_labels[label]
        ax.text(
            xi + dx,
            row_y,
            text,
            ha=ha,
            va="top",
            fontsize=8.8,
            color=COLORS["slate"],
        )

    # Direction-of-improvement cue above the CI whiskers.
    arrow_y = (y + pv["ci95"].to_numpy(dtype=float)).max() + 0.022
    ax.annotate(
        "",
        xy=(x[-1], arrow_y),
        xytext=(x[0], arrow_y),
        arrowprops={"arrowstyle": "->", "color": COLORS["green"], "linewidth": 1.3},
    )
    ax.annotate(
        r"$\gamma_{\mathrm{AS}}$ increases: "
        + f"inventory risk {x[0]:.1f} → {x[-1]:.1f}",
        ((x[0] + x[-1]) / 2.0, arrow_y + 0.006),
        ha="center",
        va="bottom",
        fontsize=8.8,
        color=COLORS["green"],
    )

    ax.set_xlim(-4, 88)
    ax.set_ylim(-0.345, 0.05)
    ax.set_title("AS frontier: less inventory risk, flat PV", pad=8)
    ax.set_xlabel("Mean squared inventory " + r"$\overline{Q_t^2}$ (shares$^2$)")
    ax.set_ylabel("Mean final portfolio value\n(USD per episode)")
    setup_axis(ax, xgrid=True)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["blue"],
            markeredgecolor="white",
            markersize=7.2,
            label=r"AS variant ($\gamma_{\mathrm{AS}}$ multiple labelled)",
        ),
        Line2D([0], [0], color=COLORS["blue"], linewidth=1.4, label="95% CI, mean final PV (24 days)"),
    ]
    ax.legend(handles=handles, loc="upper right", borderpad=0.55, handlelength=1.3)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "01_as_risk_return_frontier_readable", formats, dpi)


def plot_activity_and_fills(
    daily: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    sub = daily_stats(daily, "mean_order_submission_rate")
    fill = daily_stats(daily, "mean_fill_rate")
    x = np.arange(len(AS_RISK_ORDER), dtype=float)

    fig, (ax, ax2) = plt.subplots(
        2,
        1,
        figsize=(PANEL_SIZE[0], 4.15),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.25], "hspace": 0.18},
    )

    ax.bar(
        x,
        sub["mean"].to_numpy(dtype=float),
        width=0.58,
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.8,
    )
    for xi, value in zip(x, sub["mean"].to_numpy(dtype=float)):
        ax.text(
            xi,
            value - 0.07,
            f"{100.0 * value:.0f}%",
            ha="center",
            va="top",
            color="white",
            fontsize=9.0,
            fontweight="semibold",
        )
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylabel("Quote-submission\nrate per step")

    fill_mean = fill["mean"].to_numpy(dtype=float)
    ax2.bar(
        x,
        fill_mean,
        width=0.58,
        color=COLORS["green"],
        edgecolor="white",
        linewidth=0.8,
    )
    ax2.errorbar(
        x,
        fill_mean,
        yerr=fill["ci95"].to_numpy(dtype=float),
        fmt="none",
        ecolor=COLORS["slate"],
        elinewidth=1.2,
        capsize=3.0,
        capthick=1.2,
        zorder=3,
    )
    # Value labels sit inside the bars near the base, clear of the whiskers.
    for xi, value in zip(x, fill_mean):
        ax2.text(
            xi,
            0.0007,
            f"{100.0 * value:.2f}%",
            ha="center",
            va="bottom",
            color="white",
            fontsize=9.0,
            fontweight="semibold",
        )
    ax2.set_ylim(0, 0.0128)
    ax2.yaxis.set_major_locator(MultipleLocator(0.0025))
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=2))
    ax2.text(
        -0.44,
        0.0117,
        "whiskers: 95% CI over 24 daily means",
        ha="left",
        va="center",
        fontsize=8.8,
        color=COLORS["muted"],
    )
    ax2.set_ylabel("Realised fill rate\nper submitted quote")
    ax2.set_xlabel(AXIS_GAMMA_LABEL)
    ax2.set_xticks(x)
    ax2.set_xticklabels([AS_TICK_LABELS[label] for label in AS_RISK_ORDER])

    ax.set_title("AS keeps quoting; fills stay rare", pad=8)
    setup_axis(ax)
    setup_axis(ax2)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "02_as_activity_fill_readable", formats, dpi)


def write_caption_notes(out_dir: Path) -> Path:
    path = out_dir / "caption_suggestions.md"
    lines = [
        "# AS Baseline Figure Readability Notes",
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
    daily: pd.DataFrame,
    summary: dict,
) -> Path:
    q2 = daily_stats(daily, "mean_avg_q2")
    fill = daily_stats(daily, "mean_fill_rate")
    payload = {
        "schema_version": 1,
        "purpose": "isolated_as_baseline_readability_plots",
        "style_intent": [
            "shared style with MM/EX readable_thesis_plots",
            "symmetric baseline merged into the gamma=0 point (numerically identical)",
            "direct point labels instead of rainbow legend",
            "fill rate on its own sub-1% axis",
            "day-level 95% t confidence intervals decoded on the figures",
        ],
        "inputs": {
            "daily_csv": str(args.daily_csv),
            "summary_json": str(args.summary_json),
        },
        "as_risk_order": list(AS_RISK_ORDER),
        "gamma_hat": summary["metadata"]["calibration"]["gamma_seed"],
        "generated_files": list(generated_files),
        "caption_notes": str(caption_notes),
        "data_checks": {
            "days_per_variant": int(daily.groupby("strategy_variant")["date"].nunique().iloc[0]),
            "risk0_q2_mean": float(q2.loc["risk0", "mean"]),
            "risk1_q2_mean": float(q2.loc["risk1", "mean"]),
            "risk0_fill_rate": float(fill.loc["risk0", "mean"]),
            "symmetric_equals_risk0": bool(
                np.isclose(
                    summary["strategy_variants"]["symmetric_mm"]["mean_avg_q2"],
                    summary["strategy_variants"]["risk0"]["mean_avg_q2"],
                )
            ),
        },
    }
    path = out_dir / "plot_manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    configure_style()
    daily = load_daily(args.daily_csv)
    summary = load_summary(args.summary_json)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []
    generated_files.extend(plot_risk_return_frontier(daily, summary, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_activity_and_fills(daily, args.out_dir, args.formats, args.dpi))

    caption_notes = write_caption_notes(args.out_dir)
    manifest = write_manifest(
        args.out_dir,
        args=args,
        generated_files=generated_files,
        caption_notes=caption_notes,
        daily=daily,
        summary=summary,
    )
    print(f"Wrote {len(generated_files)} figure files to {args.out_dir}")
    print(f"Wrote caption notes: {caption_notes}")
    print(f"Wrote manifest: {manifest}")


if __name__ == "__main__":
    main()
