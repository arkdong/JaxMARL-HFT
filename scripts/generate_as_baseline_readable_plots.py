#!/usr/bin/env python3
"""
Generate readability-focused Avellaneda-Stoikov baseline figures.

This script intentionally does not import or modify
`classical_models/as_model/script/generate_as_thesis_plots.py`. It consumes the
existing AS test artifacts and writes a modernized figure set (matching the
MM/EX `readable_thesis_plots` style) plus caption notes under:

    results/AS/readable_thesis_plots/

Figure set (dose-response layout; replaces the earlier frontier/activity pair):
    01_as_inventory_dose_response_readable   mean squared inventory vs gamma multiple
    02_as_pv_dose_response_readable          mean final PV vs gamma multiple
    03_as_paired_delta_q2_readable           paired day-level delta Q^2 vs gamma = 0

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
    "risk1": "1\n(selected)",
}
# Two-sided 97.5% Student-t quantile for 23 degrees of freedom (24 test days).
T_CRIT_23 = 2.0687

COLORS = {
    "blue": "#2563EB",
    "blue_light": "#BFDBFE",
    "green": "#059669",
    "orange": "#D97706",
    "gray": "#64748B",
    "slate": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "spine": "#334155",
    "zero": "#94A3B8",
    "day_dot": "#94A3B8",
}

AXIS_GAMMA_LABEL = r"$\gamma_{\mathrm{AS}}/\hat{\gamma}_{\mathrm{AS}}$"
PANEL_SIZE = (5.0, 3.8)


FIGURE_CAPTIONS = {
    "01_as_inventory_dose_response_readable": (
        "Mean squared inventory of the AS benchmark as a function of the "
        r"risk-aversion multiple $\gamma_{\mathrm{AS}}/\hat{\gamma}_{\mathrm{AS}}$ "
        "on the 24 held-out AMZN test days. Markers are means over test days; "
        "whiskers are 95% Student-t confidence intervals over the 24 daily means. "
        r"The $\gamma_{\mathrm{AS}}=0$ variant coincides with the symmetric "
        "no-skew quoting baseline."
    ),
    "02_as_pv_dose_response_readable": (
        "Mean final portfolio value of the AS benchmark as a function of the "
        "risk-aversion multiple, same data and intervals as the inventory panel. "
        "Mean final PV is flat across the sweep."
    ),
    "03_as_paired_delta_q2_readable": (
        "Paired day-level change in mean squared inventory of each AS risk "
        r"multiple relative to $\gamma_{\mathrm{AS}}=0$ on the same 24 test "
        "days; negative values mean less inventory risk. Gray dots are "
        "individual test days (days beyond the axis limit are drawn as "
        "arrowheads with their values annotated); whiskers are 95% Student-t "
        "confidence intervals of the paired daily differences."
    ),
}


PLOT_ANALYSIS_NOTES = [
    "The earlier frontier scatter plotted mean PV against mean Q^2, but all four variants share the same PV (-0.185 to -0.183), so the 'frontier' carried no y-information and the four points plus detached labels were unreadable. The dose-response layout puts the gamma multiple on the x-axis, which is the actual treatment variable of the sweep.",
    "The no-trade origin point forced the x-axis to start at 0 and compressed the informative range (Q^2 in [47, 62]) into a third of the panel; it is dropped from the figures and mentioned in the text only.",
    "The earlier activity panel spent half the figure on four bars that all read 100% and four fill-rate bars that all read ~0.7%; both facts are single sentences in the running text and the panel is removed.",
    "The strongest statistical statement -- the paired day-level Q^2 reduction, which holds on 24/24 days at 0.5 and 1 times gamma-hat (21/24 at 0.25) -- was previously caption-only; it now has its own paired-delta figure mirroring the AC section's Figure (03_ac_paired_delta_readable).",
    "In-plot headline titles are removed; interpretation belongs to the LaTeX caption and running text.",
    "Notation is unified to gamma_AS / gamma-hat_AS across axes, tick labels, and captions.",
    "symmetric_mm remains merged into the gamma=0 point (numerically identical, mean Q^2 = 61.363 for both).",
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


def paired_daily_deltas(daily: pd.DataFrame, column: str) -> dict[str, pd.Series]:
    """Per-day paired differences of each positive-risk variant against risk0."""
    base = daily[daily["strategy_variant"] == "risk0"].set_index("date")[column]
    deltas: dict[str, pd.Series] = {}
    for variant in AS_RISK_ORDER[1:]:
        cur = daily[daily["strategy_variant"] == variant].set_index("date")[column]
        delta = (cur - base).dropna().sort_index()
        if len(delta) != len(base):
            raise ValueError(f"Unpaired days for {variant}: {len(delta)} vs {len(base)}")
        deltas[variant] = delta
    return deltas


def load_summary(summary_json: Path) -> dict:
    require_file(summary_json)
    with summary_json.open() as fh:
        return json.load(fh)


def dose_response_axis(ax: plt.Axes) -> np.ndarray:
    x = np.arange(len(AS_RISK_ORDER), dtype=float)
    ax.set_xticks(x)
    ax.set_xticklabels([AS_TICK_LABELS[label] for label in AS_RISK_ORDER])
    ax.set_xlabel(AXIS_GAMMA_LABEL)
    ax.set_xlim(-0.35, len(AS_RISK_ORDER) - 0.65)
    return x


def plot_inventory_dose_response(
    daily: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    q2 = daily_stats(daily, "mean_avg_q2")
    mean = q2["mean"].to_numpy(dtype=float)
    ci = q2["ci95"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = dose_response_axis(ax)

    ax.plot(x, mean, color=COLORS["blue"], linewidth=1.4, alpha=0.75, zorder=2)
    ax.errorbar(
        x,
        mean,
        yerr=ci,
        fmt="none",
        ecolor=COLORS["blue"],
        elinewidth=1.4,
        capsize=3.2,
        capthick=1.4,
        alpha=0.85,
        zorder=3,
    )
    ax.scatter(
        x,
        mean,
        s=58,
        marker="o",
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
    )
    for xi, value in zip(x, mean):
        ax.annotate(
            f"{value:.1f}",
            (xi, value),
            xytext=(9, 4),
            textcoords="offset points",
            fontsize=9.2,
            color=COLORS["slate"],
        )

    ax.set_ylim(0, 90)
    ax.set_ylabel("Mean squared inventory\n" + r"$\overline{Q_t^2}$ (shares$^2$)")
    setup_axis(ax)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=COLORS["blue"],
            markerfacecolor=COLORS["blue"],
            markeredgecolor="white",
            markersize=7.2,
            linewidth=1.4,
            label="mean over 24 test days",
        ),
        Line2D([0], [0], color=COLORS["blue"], linewidth=1.4, label="95% CI over daily means"),
    ]
    ax.legend(handles=handles, loc="lower left", borderpad=0.55, handlelength=1.3)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "01_as_inventory_dose_response_readable", formats, dpi)


def plot_pv_dose_response(
    daily: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    pv = daily_stats(daily, "mean_final_pv")
    mean = pv["mean"].to_numpy(dtype=float)
    ci = pv["ci95"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    x = dose_response_axis(ax)

    ax.axhline(0.0, color=COLORS["zero"], linestyle=":", linewidth=1.0, zorder=1)
    ax.plot(x, mean, color=COLORS["green"], linewidth=1.4, alpha=0.75, zorder=2)
    ax.errorbar(
        x,
        mean,
        yerr=ci,
        fmt="none",
        ecolor=COLORS["green"],
        elinewidth=1.4,
        capsize=3.2,
        capthick=1.4,
        alpha=0.85,
        zorder=3,
    )
    ax.scatter(
        x,
        mean,
        s=58,
        marker="o",
        color=COLORS["green"],
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
    )

    ax.set_ylim(-0.32, 0.06)
    ax.set_ylabel("Mean final portfolio value\n(USD per episode)")
    setup_axis(ax)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=COLORS["green"],
            markerfacecolor=COLORS["green"],
            markeredgecolor="white",
            markersize=7.2,
            linewidth=1.4,
            label="mean over 24 test days",
        ),
        Line2D([0], [0], color=COLORS["green"], linewidth=1.4, label="95% CI over daily means"),
    ]
    ax.legend(handles=handles, loc="upper right", borderpad=0.55, handlelength=1.3)
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "02_as_pv_dose_response_readable", formats, dpi)


def plot_paired_delta_q2(
    daily: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    deltas = paired_daily_deltas(daily, "mean_avg_q2")
    variants = list(deltas.keys())
    x = np.arange(len(variants), dtype=float)

    # A single extreme day (delta ~ -81 shares^2 at the selected gamma) would
    # otherwise compress every mean and CI into the top fifth of the panel, so
    # days beyond the clip line are drawn as annotated arrowheads at the edge.
    clip_bottom = -34.0

    fig, ax = plt.subplots(figsize=(6.6, 3.9))

    ax.axhline(0.0, color=COLORS["zero"], linestyle="--", linewidth=1.1, zorder=1)

    for xi, variant in zip(x, variants):
        delta = deltas[variant]
        n = len(delta)
        mean = float(delta.mean())
        halfwidth = T_CRIT_23 * float(delta.std(ddof=1)) / np.sqrt(n)
        significant = (mean + halfwidth) < 0.0 or (mean - halfwidth) > 0.0

        # Individual test days, spread deterministically by chronological rank.
        offsets = np.linspace(-0.16, 0.16, n)
        values = delta.to_numpy(dtype=float)
        shown = values >= clip_bottom
        ax.scatter(
            xi + offsets[shown],
            values[shown],
            s=17,
            color=COLORS["day_dot"],
            alpha=0.75,
            edgecolor="none",
            zorder=2,
        )
        for off, value in zip(offsets[~shown], values[~shown]):
            ax.scatter(
                [xi + off],
                [clip_bottom + 0.9],
                s=30,
                marker="v",
                color=COLORS["day_dot"],
                alpha=0.9,
                edgecolor="none",
                zorder=2,
            )
            ax.annotate(
                f"{value:.0f}",
                (xi + off, clip_bottom + 0.9),
                xytext=(6, -1),
                textcoords="offset points",
                va="center",
                fontsize=8.6,
                color=COLORS["muted"],
            )

        ax.errorbar(
            xi,
            mean,
            yerr=halfwidth,
            fmt="none",
            ecolor=COLORS["blue"],
            elinewidth=1.7,
            capsize=4.0,
            capthick=1.7,
            zorder=3,
        )
        ax.scatter(
            [xi],
            [mean],
            s=76,
            marker="o",
            facecolor=COLORS["blue"] if significant else "white",
            edgecolor=COLORS["blue"],
            linewidth=1.6,
            zorder=4,
        )

        days_lower = int((delta < 0).sum())
        ax.annotate(
            f"{days_lower}/{n}\ndays lower",
            (xi, 1.4),
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=COLORS["muted"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([AS_TICK_LABELS[v].replace("\n", " ") for v in variants])
    ax.set_xlabel(AXIS_GAMMA_LABEL)
    ax.set_xlim(-0.5, len(variants) - 0.5)
    ax.set_ylim(clip_bottom, 8.0)
    ax.set_ylabel(
        r"$\Delta$ mean squared inventory vs $\gamma_{\mathrm{AS}}=0$"
        + "\n(shares$^2$; $\\downarrow$ = less inventory risk)"
    )
    setup_axis(ax)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["blue"],
            markeredgecolor=COLORS["blue"],
            markersize=7.6,
            label="mean paired difference\n(CI excludes 0)",
        ),
        Line2D([0], [0], color=COLORS["blue"], linewidth=1.7, label="95% paired t CI\n(24 days)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["day_dot"],
            markeredgecolor="none",
            markersize=5.2,
            label="individual test day",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        borderpad=0.55,
        handlelength=1.3,
    )
    fig.tight_layout(pad=0.9)
    return save_figure(fig, out_dir, "03_as_paired_delta_q2_readable", formats, dpi)


def write_caption_notes(out_dir: Path) -> Path:
    path = out_dir / "caption_suggestions.md"
    lines = [
        "# AS Baseline Figure Readability Notes",
        "",
        "## Design Rationale (dose-response layout)",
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
    deltas = paired_daily_deltas(daily, "mean_avg_q2")
    payload = {
        "schema_version": 2,
        "purpose": "isolated_as_baseline_readability_plots",
        "style_intent": [
            "shared style with MM/EX readable_thesis_plots",
            "dose-response layout: gamma multiple on the x-axis",
            "paired day-level delta figure mirroring the AC section",
            "symmetric baseline merged into the gamma=0 point (numerically identical)",
            "no in-plot headline titles; interpretation lives in caption and text",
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
            "paired_delta_q2_days_lower": {
                variant: int((delta < 0).sum()) for variant, delta in deltas.items()
            },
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
    generated_files.extend(plot_inventory_dose_response(daily, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_pv_dose_response(daily, args.out_dir, args.formats, args.dpi))
    generated_files.extend(plot_paired_delta_q2(daily, args.out_dir, args.formats, args.dpi))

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
