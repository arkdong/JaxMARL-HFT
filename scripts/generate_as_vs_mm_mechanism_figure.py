"""Generate the single mechanism-comparison figure for Section 6.4 (AS vs learned MM).

Replaces the earlier three-figure layout (frontier, normalized response, quote-skew
proxy) with one two-panel figure:

  (a) mean squared inventory and participation rate, each relative to / alongside the
      family's own risk-neutral variant, over multiples of the family's own calibrated
      risk parameter;
  (b) correlation between episode-mean quote skew and episode-mean inventory for the
      learned MM, whose negative sign in the active regime matches the AS
      reservation-price mechanism.

Inputs (written by scripts/generate_as_vs_mm_comparison_plots.py):
  results/AS_vs_MM_comparison/thesis_plots/as_vs_mm_policy_summary.csv
  results/AS_vs_MM_comparison/thesis_plots/rl_quote_skew_proxy.csv

Outputs:
  results/AS_vs_MM_comparison/thesis_plots/06_mechanism_comparison.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = REPO_ROOT / "results" / "AS_vs_MM_comparison" / "thesis_plots"

COLORS = {
    "as": "#2563EB",
    "rl": "#D97706",
    "band": "#F1F5F9",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "spine": "#334155",
    "zero": "#94A3B8",
}

RHO_ORDER = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0]
RHO_TICKS = ["0", "0.1", "0.25", "0.5", "0.75", "1", "2", "4"]
COLLAPSE_START = 2.5  # ordinal position between 0.25 and 0.5 multiples


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 10.5,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.8,
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": COLORS["spine"],
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "legend.frameon": False,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def setup_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.85)


def ordinal_positions(multipliers: pd.Series) -> list[float]:
    return [RHO_ORDER.index(round(float(m), 4)) for m in multipliers]


def plot_mechanism_panel(ax: plt.Axes, summary: pd.DataFrame) -> None:
    as_rows = summary[summary["family"] == "AS"].sort_values("risk_multiplier")
    rl_rows = summary[summary["family"] == "Learned MM"].sort_values("risk_multiplier")

    as_x = ordinal_positions(as_rows["risk_multiplier"])
    rl_x = ordinal_positions(rl_rows["risk_multiplier"])
    as_rel_q2 = 100.0 * as_rows["mean_q2"] / as_rows["mean_q2"].iloc[0]
    rl_rel_q2 = 100.0 * rl_rows["mean_q2"] / rl_rows["mean_q2"].iloc[0]
    as_part = 100.0 * as_rows["order_submission_rate"]
    rl_part = 100.0 * rl_rows["order_submission_rate"]

    ax.axvspan(COLLAPSE_START, len(RHO_ORDER) - 0.5, color=COLORS["band"], alpha=0.9, zorder=0)

    ax.plot(as_x, as_rel_q2, "-o", color=COLORS["as"], linewidth=2.0, markersize=5.5,
            markerfacecolor="white", markeredgewidth=1.4, label="AS inventory risk", zorder=4)
    ax.plot(rl_x, rl_rel_q2, "-s", color=COLORS["rl"], linewidth=2.0, markersize=5.5,
            markerfacecolor="white", markeredgewidth=1.4, label="Learned inventory risk", zorder=4)
    ax.plot(as_x, as_part, "--o", color=COLORS["as"], linewidth=1.4, markersize=4.0,
            alpha=0.75, label="AS participation", zorder=3)
    ax.plot(rl_x, rl_part, "--s", color=COLORS["rl"], linewidth=1.4, markersize=4.0,
            alpha=0.75, label="Learned participation", zorder=3)

    ax.annotate("78%", (as_x[-1], as_rel_q2.iloc[-1]), textcoords="offset points",
                xytext=(2, -14), fontsize=8.4, color=COLORS["as"], fontweight="semibold")
    ax.annotate("52%", (rl_x[2], rl_rel_q2.iloc[2]), textcoords="offset points",
                xytext=(-4, 9), fontsize=8.4, color=COLORS["rl"], fontweight="semibold",
                ha="right")
    ax.annotate("participation\ncollapses to <5%", (5.2, 10.0), fontsize=8.0,
                color=COLORS["muted"], ha="center")

    ax.set_xticks(range(len(RHO_ORDER)))
    ax.set_xticklabels(RHO_TICKS)
    ax.set_xlim(-0.4, len(RHO_ORDER) - 0.5)
    ax.set_ylim(-5, 112)
    ax.set_xlabel("Multiple of own calibrated risk parameter (equal spacing)")
    ax.set_ylabel("Percent of own risk-neutral level")
    ax.set_title("(a) Only the learned MM stops participating", loc="left", fontsize=9.8)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.28), handlelength=2.2)


def plot_skew_panel(ax: plt.Axes, proxy: pd.DataFrame) -> None:
    proxy = proxy.sort_values("rho_multiplier")
    x = ordinal_positions(proxy["rho_multiplier"])
    corr = proxy["corr_quote_skew_inventory"]

    ax.axvspan(COLLAPSE_START, len(RHO_ORDER) - 0.5, color=COLORS["band"], alpha=0.9, zorder=0)
    ax.bar(x, corr, width=0.62, color=COLORS["rl"], edgecolor="white", linewidth=1.0, zorder=3)
    ax.axhline(0.0, linestyle=":", linewidth=1.0, color=COLORS["zero"])

    ax.annotate("AS-like: quotes lean\nagainst inventory",
                (1.0, 0.12), fontsize=8.2, color=COLORS["muted"], ha="center")
    ax.annotate("degenerate:\n<5% of steps quoted",
                (5.5, -0.55), fontsize=8.2, color=COLORS["muted"], ha="center")

    ax.set_xticks(range(len(RHO_ORDER)))
    ax.set_xticklabels(RHO_TICKS)
    ax.set_xlim(-0.6, len(RHO_ORDER) - 0.4)
    ax.set_ylim(-1.0, 0.35)
    ax.set_xlabel(r"$\rho_{\mathrm{MM}}/\rho^\star_{\mathrm{MM}}$ (equal spacing)")
    ax.set_ylabel("Corr(episode quote skew, inventory)")
    ax.set_title("(b) Quote skew is AS-like only while active", loc="left", fontsize=9.8)


def update_manifest(outputs: list[str]) -> None:
    manifest_path = PLOTS_DIR / "plot_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    for out in outputs:
        if out not in manifest.get("outputs", []):
            manifest.setdefault("outputs", []).append(out)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"])
    args = parser.parse_args()

    summary = pd.read_csv(PLOTS_DIR / "as_vs_mm_policy_summary.csv")
    proxy = pd.read_csv(PLOTS_DIR / "rl_quote_skew_proxy.csv")

    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    for ax in axes:
        setup_axis(ax)
    plot_mechanism_panel(axes[0], summary)
    plot_skew_panel(axes[1], proxy)
    fig.tight_layout(w_pad=2.0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fmt in args.formats:
        out = args.out_dir / f"06_mechanism_comparison.{fmt}"
        fig.savefig(out, bbox_inches="tight")
        outputs.append(str(out.relative_to(REPO_ROOT)))
        print(f"wrote {out}")
    update_manifest(outputs)


if __name__ == "__main__":
    main()
