#!/usr/bin/env python3
"""
Generate readability-focused thesis figures for the 4x4 combo risk grid
(rho_MM x rho_EX), replacing results/Combo_risk_sweep/thesis_plots/.

Default inputs:
    runs/combo_risk_all_test_24412321/results/combo_risk_sweep_all_test/
        combo_risk_all_test_episode_metrics.csv
        combo_risk_sweep_all_manifest.json

Outputs:
    results/Combo_risk_sweep/readable_thesis_plots/
        01_mm_q2_heatmap_readable.png/pdf
        02_ex_x2_heatmap_readable.png/pdf
        03_mm_no_trade_heatmap_readable.png/pdf
        04_ex_completion_heatmap_readable.png/pdf
        05_interaction_lines_readable.png/pdf
        combo_risk_sweep_summary.csv
        caption_suggestions.md
        plot_manifest.json

Changes relative to the original thesis_plots set:
- Panels are sized for their final print width (half of the 147mm text
  width for heatmaps, full width for the interaction figure), so fonts
  land at ~9-10pt in the compiled PDF instead of ~6.5pt.
- The grid origin is bottom-left: rho_MM increases upward, matching the
  thesis captions and the usual parameter-grid convention.
- Colorbars and in-figure titles are dropped: every cell is annotated
  with its mean, and the LaTeX subcaptions name the panels.
- Rate heatmaps use fixed, honest colour domains (no-trade 0-100%,
  completion 90-100%) so shading is comparable across figures.
- Interaction lines encode the ordered partner multiplier with a
  single-hue light-to-dark ramp plus distinct markers, add 95% CI error
  bars, and keep legends out of the data.
- The final-PV and slippage heatmaps are intentionally not part of this
  set: their cell differences are small relative to per-episode
  dispersion, so the text and corner table report them instead.

All figures use the learned--learned (LL) pairing on the held-out test
period, matching the headline numbers of the single-coefficient sweeps.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "jaxmarl_hft_matplotlib"),
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402


DEFAULT_INPUT_DIR = Path(
    "runs/combo_risk_all_test_24412321/results/combo_risk_sweep_all_test"
)
DEFAULT_OUT_DIR = Path("results/Combo_risk_sweep/readable_thesis_plots")

MULT_ORDER = ("0", "0p25", "0p5", "1")
MULT_LABELS = {"0": "0", "0p25": "0.25", "0p5": "0.5", "1": "1"}

MM_AXIS_LABEL = r"$\rho_{\mathrm{MM}}/\rho_{\mathrm{MM}}^\star$"
EX_AXIS_LABEL = r"$\rho_{\mathrm{EX}}/\rho_{\mathrm{EX}}^\star$"

REQUIRED_EPISODE_COLUMNS = (
    "restore_run",
    "mm_mult",
    "ex_mult",
    "rho_mm",
    "rho_ex",
    "checkpoint_step",
    "combo",
    "env_index",
    "mean_squared_inventory",
    "final_portfolio_value",
    "no_trade_rate_mm",
    "mean_market_share",
    "mean_squared_remaining_qty",
    "completion_rate",
    "completion_step",
    "sum_slippage",
    "final_quant_left_before_terminal",
)

SUMMARY_METRICS = (
    "mean_squared_inventory",
    "final_portfolio_value",
    "no_trade_rate_mm",
    "mean_market_share",
    "max_abs_inventory",
    "mean_squared_remaining_qty",
    "completion_rate",
    "completion_step",
    "sum_slippage",
    "final_quant_left_before_terminal",
)

COLORS = {
    "slate": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "spine": "#334155",
}

# Ordered (light -> dark) single-hue ramps for the four multiplier levels
# in the interaction figure: blue for rho_MM levels, orange for rho_EX
# levels, so the hue itself says which agent's coefficient the legend
# refers to. Markers differ per level as a colour-independent backup.
RAMP_MM = ("#93C5FD", "#60A5FA", "#2563EB", "#1E3A8A")
RAMP_EX = ("#FDBA74", "#FB923C", "#EA580C", "#7C2D12")
LEVEL_MARKERS = ("o", "s", "^", "D")

CMAP_BLUE = LinearSegmentedColormap.from_list(
    "thesis_blue", ["#EFF6FF", "#93C5FD", "#2563EB", "#1E3A8A"]
)
CMAP_GREEN = LinearSegmentedColormap.from_list(
    "thesis_green", ["#ECFDF5", "#6EE7B7", "#059669", "#064E3B"]
)
CMAP_ORANGE = LinearSegmentedColormap.from_list(
    "thesis_orange", ["#FFF7ED", "#FDBA74", "#D97706", "#7C2D12"]
)

# Sized for the compiled thesis: heatmaps print at 0.41 * 147mm, the
# interaction figure at 0.78 * 147mm, so fonts keep ~70-78% of their size.
HEATMAP_SIZE = (3.05, 2.95)
INTERACTION_SIZE = (6.5, 2.95)


FIGURE_CAPTIONS = {
    "01_mm_q2_heatmap_readable": (
        "MM mean squared inventory over the combo grid (shares^2, log colour "
        "scale). rho_MM increases upward, rho_EX to the right; darker cells "
        "are larger and every cell is annotated with its mean +/- 95% CI over "
        "4096 learned--learned test episodes."
    ),
    "02_ex_x2_heatmap_readable": (
        "EX mean squared remaining quantity over the combo grid (x10^3 "
        "shares^2, linear colour scale spanning the observed range). Values "
        "fall to the right in every row; annotations show mean +/- 95% CI."
    ),
    "03_mm_no_trade_heatmap_readable": (
        "MM no-trade rate with the colour domain anchored to 0-100%, so the "
        "two-regime split (active rows below ~25%, inactive top row above "
        "97%) is visible directly from the shading."
    ),
    "04_ex_completion_heatmap_readable": (
        "EX completion rate with the colour domain anchored to 90-100%; "
        "completion improves to the right in every row."
    ),
    "05_interaction_lines_readable": (
        "Interaction view: each panel plots one agent's risk variable "
        "against its own multiplier, with one curve per level of the "
        "partner's multiplier (light to dark). Error bars are 95% CIs and "
        "are mostly smaller than the markers; approximately parallel curves "
        "indicate approximately additive effects."
    ),
}

PLOT_ANALYSIS_NOTES = [
    "The original heatmap PDFs are 4.7in wide but print at ~2.9in (half of the 147mm text width), so the 9.5pt fonts land at ~6.5pt; the readable set is sized for its final print width.",
    "The original grid put rho_MM=0 at the top while the thesis captions say rho_MM increases upward and call the rho_MM^star row the top row; the readable set uses a bottom-left origin so figures and captions agree.",
    "Colorbars were redundant (every cell is annotated) and consumed roughly a quarter of each panel; the negated-tick 'darker = larger loss' colorbars were confusing. The readable heatmaps drop colorbars and in-figure titles entirely.",
    "The completion heatmap normalised colour to the observed min-max although the caption promised a fixed 90-100% domain; the readable version anchors completion to 90-100% and no-trade to 0-100%.",
    "The interaction figure coloured an ordered multiplier (0 -> 1) with categorical hues and showed no uncertainty; the readable version uses light-to-dark single-hue ramps (blue = rho_MM levels, orange = rho_EX levels), distinct markers per level, and 95% CI error bars.",
    "The final-PV and slippage heatmaps are dropped from the figure set: slippage cell means span only -849 to -899 with 95% CIs of +/-173 to +/-203, and final-PV differences in the active rows are similarly dominated by dispersion, so those numbers are better reported in the text and corner table.",
    "Every heatmap cell now carries its 95% CI as a small second annotation line, so per-cell sampling uncertainty is visible without a separate appendix lookup; panels are sized down (~3in heatmaps, 6.5in interaction) to print at 0.41/0.78 of the text width.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate readability-focused combo risk-grid figures.",
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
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
            "axes.titlesize": 12.2,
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
            "legend.frameon": False,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "grid.alpha": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required file is empty: {path}")


def read_json_required(path: Path) -> dict:
    require_file(path)
    with path.open() as f:
        return json.load(f)


def validate_columns(df: pd.DataFrame, required: Sequence[str], *, source: Path) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def ci95(series: pd.Series) -> float:
    values = series.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size <= 1:
        return float("nan")
    return float(1.96 * values.std(ddof=1) / np.sqrt(values.size))


def load_episode_metrics(input_dir: Path, combo: str) -> pd.DataFrame:
    manifest = read_json_required(input_dir / "combo_risk_sweep_all_manifest.json")
    time_period = str(manifest.get("time_period", "")).lower()
    if time_period != "test":
        raise ValueError(
            f"Expected manifest time_period='test', got {manifest.get('time_period')!r}"
        )

    csv_path = Path(str(manifest["aggregate_episode_csv"]))
    if not csv_path.is_absolute():
        csv_path = input_dir / csv_path.name
    require_file(csv_path)

    df = pd.read_csv(csv_path, low_memory=False)
    validate_columns(df, REQUIRED_EPISODE_COLUMNS, source=csv_path)

    df = df[df["combo"].astype(str).str.upper() == combo.upper()].copy()
    if df.empty:
        raise ValueError(f"No rows found for combo={combo!r} in {csv_path}")

    df["mm_mult"] = pd.Categorical(df["mm_mult"].astype(str), MULT_ORDER, ordered=True)
    df["ex_mult"] = pd.Categorical(df["ex_mult"].astype(str), MULT_ORDER, ordered=True)
    if df["mm_mult"].isna().any() or df["ex_mult"].isna().any():
        raise ValueError("Unexpected mm_mult/ex_mult labels in the aggregate CSV")

    counts = df.groupby(["mm_mult", "ex_mult"], observed=True).size()
    if len(counts) != len(MULT_ORDER) ** 2:
        raise ValueError(
            f"Expected {len(MULT_ORDER) ** 2} grid cells, found {len(counts)}"
        )
    if counts.nunique() != 1:
        raise ValueError(f"Unbalanced episode counts per cell: {sorted(set(counts))}")

    return df


def build_summary(metrics: pd.DataFrame, combo: str) -> pd.DataFrame:
    rows = []
    for (mm_mult, ex_mult), cell in metrics.groupby(
        ["mm_mult", "ex_mult"], observed=True
    ):
        row: dict[str, object] = {
            "combo": combo,
            "mm_mult": MULT_LABELS[str(mm_mult)],
            "ex_mult": MULT_LABELS[str(ex_mult)],
            "rho_mm": float(cell["rho_mm"].iloc[0]),
            "rho_ex": float(cell["rho_ex"].iloc[0]),
            "restore_run": str(cell["restore_run"].iloc[0]),
            "checkpoint_step": int(cell["checkpoint_step"].iloc[0]),
            "n_episodes": int(len(cell)),
        }
        for metric in SUMMARY_METRICS:
            if metric not in cell.columns:
                continue
            values = pd.to_numeric(cell[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_ci95"] = ci95(values)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        ["mm_mult", "ex_mult"],
        key=lambda col: col.map({MULT_LABELS[m]: i for i, m in enumerate(MULT_ORDER)}),
    ).reset_index(drop=True)
    return summary


def cell_grid(summary: pd.DataFrame, column: str) -> np.ndarray:
    grid = np.full((len(MULT_ORDER), len(MULT_ORDER)), np.nan)
    labels = [MULT_LABELS[m] for m in MULT_ORDER]
    for _, row in summary.iterrows():
        i = labels.index(str(row["mm_mult"]))
        j = labels.index(str(row["ex_mult"]))
        grid[i, j] = float(row[column])
    if not np.isfinite(grid).all():
        raise ValueError(f"Grid for {column} has missing cells")
    return grid


def annotation_color(cmap, norm, value: float) -> str:
    r, g, b, _ = cmap(norm(value))
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < 0.55 else COLORS["slate"]


def plot_heatmap(
    grid: np.ndarray,
    *,
    cmap,
    fmt: Callable[[float], str],
    out_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
    log_scale: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    ci_grid: np.ndarray | None = None,
    fmt_ci: Callable[[float], str] | None = None,
) -> list[str]:
    if log_scale:
        norm = LogNorm(vmin=np.nanmin(grid), vmax=np.nanmax(grid))
    else:
        norm = Normalize(
            vmin=np.nanmin(grid) if vmin is None else vmin,
            vmax=np.nanmax(grid) if vmax is None else vmax,
        )

    fig, ax = plt.subplots(figsize=HEATMAP_SIZE)
    # origin="lower" puts the rho_MM = 0 row at the bottom, so risk
    # aversion increases upward as stated in the thesis captions.
    ax.imshow(grid, cmap=cmap, norm=norm, aspect="equal", origin="lower")

    tick_labels = [MULT_LABELS[m] for m in MULT_ORDER]
    ax.set_xticks(np.arange(len(MULT_ORDER)), tick_labels)
    ax.set_yticks(np.arange(len(MULT_ORDER)), tick_labels)
    ax.set_xlabel(EX_AXIS_LABEL)
    ax.set_ylabel(MM_AXIS_LABEL)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(-0.5, len(MULT_ORDER)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MULT_ORDER)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(which="minor", length=0)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            color = annotation_color(cmap, norm, grid[i, j])
            if ci_grid is not None and fmt_ci is not None:
                ax.text(
                    j,
                    i + 0.12,
                    fmt(grid[i, j]),
                    ha="center",
                    va="center",
                    fontsize=10.4,
                    color=color,
                )
                ax.text(
                    j,
                    i - 0.26,
                    f"±{fmt_ci(ci_grid[i, j])}",
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    alpha=0.85,
                    color=color,
                )
            else:
                ax.text(
                    j,
                    i,
                    fmt(grid[i, j]),
                    ha="center",
                    va="center",
                    fontsize=10.4,
                    color=color,
                )

    fig.tight_layout(pad=0.4)
    return save_figure(fig, out_dir, stem, formats, dpi)


def plot_interaction_lines(
    summary: pd.DataFrame,
    *,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    labels = [MULT_LABELS[m] for m in MULT_ORDER]
    x = np.arange(len(labels))

    q2 = cell_grid(summary, "mean_squared_inventory_mean")
    q2_ci = cell_grid(summary, "mean_squared_inventory_ci95")
    x2 = cell_grid(summary, "mean_squared_remaining_qty_mean")
    x2_ci = cell_grid(summary, "mean_squared_remaining_qty_ci95")

    fig, (ax_mm, ax_ex) = plt.subplots(1, 2, figsize=INTERACTION_SIZE)

    for j, ex_label in enumerate(labels):
        ax_mm.errorbar(
            x,
            q2[:, j],
            yerr=q2_ci[:, j],
            marker=LEVEL_MARKERS[j],
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            linewidth=1.8,
            capsize=2.5,
            elinewidth=1.0,
            color=RAMP_EX[j],
            label=ex_label,
        )
    ax_mm.set_yscale("log")
    ax_mm.set_xticks(x, labels)
    ax_mm.set_xlabel(MM_AXIS_LABEL)
    ax_mm.set_ylabel(r"MM mean $Q_t^2$ (shares$^2$, log)")
    ax_mm.set_title("Market maker", pad=8)
    ax_mm.legend(title=EX_AXIS_LABEL, ncols=2, loc="lower left", columnspacing=1.0)

    for i, mm_label in enumerate(labels):
        ax_ex.errorbar(
            x,
            x2[i, :] / 1000.0,
            yerr=x2_ci[i, :] / 1000.0,
            marker=LEVEL_MARKERS[i],
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            linewidth=1.8,
            capsize=2.5,
            elinewidth=1.0,
            color=RAMP_MM[i],
            label=mm_label,
        )
    ax_ex.set_xticks(x, labels)
    ax_ex.set_xlabel(EX_AXIS_LABEL)
    ax_ex.set_ylabel(r"EX mean $X_t^2$ ($\times 10^3$ shares$^2$)")
    ax_ex.set_title("Execution agent", pad=8)
    ax_ex.legend(title=MM_AXIS_LABEL, ncols=2, loc="upper right", columnspacing=1.0)

    for ax in (ax_mm, ax_ex):
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        ax.margins(x=0.05)
        ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(COLORS["spine"])

    fig.tight_layout(pad=0.5, w_pad=1.6)
    return save_figure(fig, out_dir, "05_interaction_lines_readable", formats, dpi)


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


def fmt_q2(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def fmt_q2_ci(value: float) -> str:
    if value >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def fmt_thousands(value: float) -> str:
    return f"{value / 1000.0:.1f}k"


def fmt_thousands_ci(value: float) -> str:
    return f"{value / 1000.0:.1f}k"


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def fmt_pct_ci(value: float) -> str:
    pct = 100.0 * value
    if pct < 0.1:
        return f"{pct:.2f}pp"
    return f"{pct:.1f}pp"


def monotonicity_checks(summary: pd.DataFrame) -> dict[str, object]:
    q2 = cell_grid(summary, "mean_squared_inventory_mean")
    x2 = cell_grid(summary, "mean_squared_remaining_qty_mean")
    q2_monotone_cols = int(sum(np.all(np.diff(q2[:, j]) < 0) for j in range(q2.shape[1])))
    x2_monotone_rows = int(sum(np.all(np.diff(x2[i, :]) < 0) for i in range(x2.shape[0])))
    return {
        "mm_q2_strictly_decreasing_columns": q2_monotone_cols,
        "ex_x2_strictly_decreasing_rows": x2_monotone_rows,
        "n_levels": len(MULT_ORDER),
        "mm_q2_range": [float(np.nanmin(q2)), float(np.nanmax(q2))],
        "ex_x2_range": [float(np.nanmin(x2)), float(np.nanmax(x2))],
    }


def write_caption_suggestions(out_dir: Path) -> Path:
    lines = ["# Combo Risk-Grid Figure Readability Notes", "", "## Current Plot Analysis", ""]
    lines += [f"- {note}" for note in PLOT_ANALYSIS_NOTES]
    lines += ["", "## Suggested Captions", ""]
    for stem, caption in FIGURE_CAPTIONS.items():
        lines += [f"### `{stem}`", caption, ""]
    path = out_dir / "caption_suggestions.md"
    path.write_text("\n".join(lines))
    return path


def main() -> None:
    args = parse_args()
    configure_style()

    metrics = load_episode_metrics(args.input_dir, args.combo)
    summary = build_summary(metrics, args.combo)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = args.out_dir / "combo_risk_sweep_summary.csv"
    summary.to_csv(summary_csv, index=False)

    outputs: list[str] = [str(summary_csv)]

    outputs += plot_heatmap(
        cell_grid(summary, "mean_squared_inventory_mean"),
        cmap=CMAP_BLUE,
        fmt=fmt_q2,
        out_dir=args.out_dir,
        stem="01_mm_q2_heatmap_readable",
        formats=args.formats,
        dpi=args.dpi,
        log_scale=True,
        ci_grid=cell_grid(summary, "mean_squared_inventory_ci95"),
        fmt_ci=fmt_q2_ci,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "mean_squared_remaining_qty_mean"),
        cmap=CMAP_BLUE,
        fmt=fmt_thousands,
        out_dir=args.out_dir,
        stem="02_ex_x2_heatmap_readable",
        formats=args.formats,
        dpi=args.dpi,
        ci_grid=cell_grid(summary, "mean_squared_remaining_qty_ci95"),
        fmt_ci=fmt_thousands_ci,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "no_trade_rate_mm_mean"),
        cmap=CMAP_ORANGE,
        fmt=fmt_pct,
        out_dir=args.out_dir,
        stem="03_mm_no_trade_heatmap_readable",
        formats=args.formats,
        dpi=args.dpi,
        vmin=0.0,
        vmax=1.0,
        ci_grid=cell_grid(summary, "no_trade_rate_mm_ci95"),
        fmt_ci=fmt_pct_ci,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "completion_rate_mean"),
        cmap=CMAP_GREEN,
        fmt=fmt_pct,
        out_dir=args.out_dir,
        stem="04_ex_completion_heatmap_readable",
        formats=args.formats,
        dpi=args.dpi,
        vmin=0.90,
        vmax=1.0,
        ci_grid=cell_grid(summary, "completion_rate_ci95"),
        fmt_ci=fmt_pct_ci,
    )
    outputs += plot_interaction_lines(
        summary,
        out_dir=args.out_dir,
        formats=args.formats,
        dpi=args.dpi,
    )

    captions_path = write_caption_suggestions(args.out_dir)
    outputs.append(str(captions_path))

    checks = monotonicity_checks(summary)
    manifest = {
        "schema_version": 1,
        "purpose": "combo_risk_sweep_readable_thesis_plots",
        "combo": args.combo,
        "input_dir": str(args.input_dir),
        "aggregate_episode_csv": str(
            read_json_required(args.input_dir / "combo_risk_sweep_all_manifest.json")[
                "aggregate_episode_csv"
            ]
        ),
        "n_episodes_per_cell": int(summary["n_episodes"].iloc[0]),
        "grid_orientation": "origin lower: rho_MM increases upward, rho_EX to the right",
        "cell_annotations": "mean with 95% CI second line in every heatmap cell",
        "fixed_color_domains": {
            "no_trade_rate_mm": [0.0, 1.0],
            "completion_rate": [0.90, 1.0],
        },
        "dropped_figures": ["final_portfolio_value", "sum_slippage"],
        "story_checks": checks,
        "outputs": sorted(outputs),
    }
    manifest_path = args.out_dir / "plot_manifest.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print("[combo readable] wrote", summary_csv)
    print("[combo readable] story checks:", checks)
    print("[combo readable] wrote", manifest_path)
    print(
        "[combo readable] figures:",
        len([o for o in outputs if o.endswith(('.png', '.pdf'))]),
    )


if __name__ == "__main__":
    main()
