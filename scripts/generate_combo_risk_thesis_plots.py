#!/usr/bin/env python3
"""
Generate thesis-ready plots for the 4x4 combo risk grid (rho_MM x rho_EX).

Default inputs:
    runs/combo_risk_all_test_24412321/results/combo_risk_sweep_all_test/
        combo_risk_all_test_episode_metrics.csv
        combo_risk_sweep_all_manifest.json

Outputs:
    results/Combo_risk_sweep/thesis_plots/
        01_heatmap_mm_mean_q2.png/pdf
        02_heatmap_mm_final_pv.png/pdf
        03_heatmap_ex_mean_x2.png/pdf
        04_heatmap_ex_completion.png/pdf
        05_heatmap_ex_slippage.png/pdf
        06_heatmap_mm_no_trade.png/pdf
        07_interaction_lines.png/pdf
        combo_risk_sweep_summary.csv
        plot_manifest.json

All figures use the learned--learned (LL) pairing, matching the headline
numbers of the MM and EX risk-sweep sections.
"""

from __future__ import annotations

import argparse
import json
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402


DEFAULT_INPUT_DIR = Path(
    "runs/combo_risk_all_test_24412321/results/combo_risk_sweep_all_test"
)
DEFAULT_OUT_DIR = Path("results/Combo_risk_sweep/thesis_plots")

MULT_ORDER = ("0", "0p25", "0p5", "1")
MULT_LABELS = {"0": "0", "0p25": "0.25", "0p5": "0.5", "1": "1"}

MM_AXIS_LABEL = r"$\rho_{\mathrm{MM}} / \rho^\star_{\mathrm{MM}}$"
EX_AXIS_LABEL = r"$\rho_{\mathrm{EX}} / \rho^\star_{\mathrm{EX}}$"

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
    "blue": "#2563EB",
    "orange": "#D97706",
    "green": "#059669",
    "red": "#DC2626",
    "gray": "#64748B",
    "light_gray": "#CBD5E1",
    "very_light_gray": "#F1F5F9",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "spine": "#334155",
}

# Fixed categorical order for the four multiplier levels (interaction lines).
LEVEL_COLORS = (COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"])

# Single-hue sequential ramps built from the thesis palette (light -> dark, so
# lightness alone carries the magnitude; every cell is also annotated).
CMAP_BLUE = LinearSegmentedColormap.from_list(
    "thesis_blue", ["#EFF6FF", "#93C5FD", "#2563EB", "#1E3A8A"]
)
CMAP_RED = LinearSegmentedColormap.from_list(
    "thesis_red", ["#FEF2F2", "#FCA5A5", "#DC2626", "#7F1D1D"]
)
CMAP_GREEN = LinearSegmentedColormap.from_list(
    "thesis_green", ["#ECFDF5", "#6EE7B7", "#059669", "#064E3B"]
)
CMAP_ORANGE = LinearSegmentedColormap.from_list(
    "thesis_orange", ["#FFF7ED", "#FDBA74", "#D97706", "#7C2D12"]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate thesis-ready combo risk-grid figures.",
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
        help="Output directory for figures, summary CSV, and plot manifest.",
    )
    parser.add_argument(
        "--combo",
        default="LL",
        help="Policy pairing to plot (default: LL).",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=("png", "pdf"),
        help="Figure formats to write.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Raster DPI for PNG output.",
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


def cell_grid(summary: pd.DataFrame, metric: str) -> np.ndarray:
    grid = np.full((len(MULT_ORDER), len(MULT_ORDER)), np.nan)
    labels = [MULT_LABELS[m] for m in MULT_ORDER]
    for _, row in summary.iterrows():
        i = labels.index(str(row["mm_mult"]))
        j = labels.index(str(row["ex_mult"]))
        grid[i, j] = float(row[f"{metric}_mean"])
    if not np.isfinite(grid).all():
        raise ValueError(f"Grid for {metric} has missing cells")
    return grid


def annotation_color(cmap, norm, value: float) -> str:
    r, g, b, _ = cmap(norm(value))
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < 0.55 else COLORS["text"]


def plot_heatmap(
    grid: np.ndarray,
    *,
    title: str,
    cbar_label: str,
    cmap,
    fmt,
    out_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
    log_scale: bool = False,
    reverse_scale: bool = False,
) -> list[str]:
    display = -grid if reverse_scale else grid
    if log_scale:
        norm = LogNorm(vmin=np.nanmin(display), vmax=np.nanmax(display))
    else:
        norm = Normalize(vmin=np.nanmin(display), vmax=np.nanmax(display))

    fig, ax = plt.subplots(figsize=(4.7, 3.9))
    mesh = ax.imshow(display, cmap=cmap, norm=norm, aspect="equal")

    tick_labels = [MULT_LABELS[m] for m in MULT_ORDER]
    ax.set_xticks(np.arange(len(MULT_ORDER)), tick_labels)
    ax.set_yticks(np.arange(len(MULT_ORDER)), tick_labels)
    ax.set_xlabel(EX_AXIS_LABEL)
    ax.set_ylabel(MM_AXIS_LABEL)
    ax.set_title(title, pad=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # 2px-equivalent white separation between cells.
    ax.set_xticks(np.arange(-0.5, len(MULT_ORDER)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MULT_ORDER)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", length=0)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(
                j,
                i,
                fmt(grid[i, j]),
                ha="center",
                va="center",
                fontsize=8.6,
                color=annotation_color(cmap, norm, display[i, j]),
            )

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=8.8)
    cbar.outline.set_visible(False)
    if reverse_scale:
        ticks = cbar.get_ticks()
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f"{0.0 if t == 0 else -t:g}" for t in ticks])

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

    q2 = cell_grid(summary, "mean_squared_inventory")
    x2 = cell_grid(summary, "mean_squared_remaining_qty")

    fig, (ax_mm, ax_ex) = plt.subplots(1, 2, figsize=(8.6, 3.7))

    for j, ex_label in enumerate(labels):
        ax_mm.plot(
            x,
            q2[:, j],
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=LEVEL_COLORS[j],
            label=ex_label,
        )
    ax_mm.set_yscale("log")
    ax_mm.set_xticks(x, labels)
    ax_mm.set_xlabel(MM_AXIS_LABEL)
    ax_mm.set_ylabel(r"MM mean $Q_t^2$ (log scale)")
    ax_mm.set_title("MM inventory risk", pad=8)
    ax_mm.legend(title=EX_AXIS_LABEL, ncols=2)

    for i, mm_label in enumerate(labels):
        ax_ex.plot(
            x,
            x2[i, :] / 1000.0,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=LEVEL_COLORS[i],
            label=mm_label,
        )
    ax_ex.set_xticks(x, labels)
    ax_ex.set_xlabel(EX_AXIS_LABEL)
    ax_ex.set_ylabel(r"EX mean $X_t^2$ ($\times 10^3$)")
    ax_ex.set_title("EX remaining-position risk", pad=8)
    ax_ex.legend(title=MM_AXIS_LABEL, ncols=2)

    for ax in (ax_mm, ax_ex):
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        ax.margins(x=0.04)
        ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(COLORS["spine"])

    fig.tight_layout()
    return save_figure(fig, out_dir, "07_interaction_lines", formats, dpi)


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


def fmt_pv(value: float) -> str:
    return f"{value:.1f}"


def fmt_thousands(value: float) -> str:
    return f"{value / 1000.0:.1f}k"


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def fmt_slippage(value: float) -> str:
    return f"{value:.0f}"


def monotonicity_checks(summary: pd.DataFrame) -> dict[str, object]:
    q2 = cell_grid(summary, "mean_squared_inventory")
    x2 = cell_grid(summary, "mean_squared_remaining_qty")
    q2_monotone_cols = int(sum(np.all(np.diff(q2[:, j]) < 0) for j in range(q2.shape[1])))
    x2_monotone_rows = int(sum(np.all(np.diff(x2[i, :]) < 0) for i in range(x2.shape[0])))
    return {
        "mm_q2_strictly_decreasing_columns": q2_monotone_cols,
        "ex_x2_strictly_decreasing_rows": x2_monotone_rows,
        "n_levels": len(MULT_ORDER),
        "mm_q2_range": [float(np.nanmin(q2)), float(np.nanmax(q2))],
        "ex_x2_range": [float(np.nanmin(x2)), float(np.nanmax(x2))],
    }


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
        cell_grid(summary, "mean_squared_inventory"),
        title="MM inventory risk (mean $Q_t^2$)",
        cbar_label="mean squared inventory (log scale)",
        cmap=CMAP_BLUE,
        fmt=fmt_q2,
        out_dir=args.out_dir,
        stem="01_heatmap_mm_mean_q2",
        formats=args.formats,
        dpi=args.dpi,
        log_scale=True,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "final_portfolio_value"),
        title="MM final portfolio value",
        cbar_label="final portfolio value (darker = larger loss)",
        cmap=CMAP_RED,
        fmt=fmt_pv,
        out_dir=args.out_dir,
        stem="02_heatmap_mm_final_pv",
        formats=args.formats,
        dpi=args.dpi,
        reverse_scale=True,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "mean_squared_remaining_qty"),
        title="EX remaining-position risk (mean $X_t^2$)",
        cbar_label="mean squared remaining quantity",
        cmap=CMAP_BLUE,
        fmt=fmt_thousands,
        out_dir=args.out_dir,
        stem="03_heatmap_ex_mean_x2",
        formats=args.formats,
        dpi=args.dpi,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "completion_rate"),
        title="EX completion rate",
        cbar_label="completion rate",
        cmap=CMAP_GREEN,
        fmt=fmt_pct,
        out_dir=args.out_dir,
        stem="04_heatmap_ex_completion",
        formats=args.formats,
        dpi=args.dpi,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "sum_slippage"),
        title="EX execution-cost proxy (sum slippage)",
        cbar_label="sum slippage (darker = more costly)",
        cmap=CMAP_ORANGE,
        fmt=fmt_slippage,
        out_dir=args.out_dir,
        stem="05_heatmap_ex_slippage",
        formats=args.formats,
        dpi=args.dpi,
        reverse_scale=True,
    )
    outputs += plot_heatmap(
        cell_grid(summary, "no_trade_rate_mm"),
        title="MM no-trade rate",
        cbar_label="no-trade rate",
        cmap=CMAP_ORANGE,
        fmt=fmt_pct,
        out_dir=args.out_dir,
        stem="06_heatmap_mm_no_trade",
        formats=args.formats,
        dpi=args.dpi,
    )
    outputs += plot_interaction_lines(
        summary,
        out_dir=args.out_dir,
        formats=args.formats,
        dpi=args.dpi,
    )

    checks = monotonicity_checks(summary)
    manifest = {
        "schema_version": 1,
        "purpose": "combo_risk_sweep_thesis_plots",
        "combo": args.combo,
        "input_dir": str(args.input_dir),
        "aggregate_episode_csv": str(
            read_json_required(args.input_dir / "combo_risk_sweep_all_manifest.json")[
                "aggregate_episode_csv"
            ]
        ),
        "n_episodes_per_cell": int(summary["n_episodes"].iloc[0]),
        "story_checks": checks,
        "outputs": sorted(outputs),
    }
    manifest_path = args.out_dir / "plot_manifest.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print("[combo plots] wrote", summary_csv)
    print("[combo plots] story checks:", checks)
    print("[combo plots] wrote", manifest_path)
    print("[combo plots] figures:", len([o for o in outputs if not o.endswith('.csv')]))


if __name__ == "__main__":
    main()
