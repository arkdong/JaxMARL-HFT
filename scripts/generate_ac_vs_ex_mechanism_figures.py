"""Generate the two condensed figures for Section 6.6 (AC vs learned EX).

Replaces the earlier four-figure layout (trajectories, front-loading response,
inverted-axis frontier, style decomposition) with two figures:

  06_schedule_comparison: remaining-quantity schedules, AC (exact deterministic)
     next to the learned agent (effective AC schedules). The saturated middle of
     the learned sweep (rho_EX = 0.25..2, kappa_eff 2.29..2.68) is drawn as a
     single shaded band instead of five overlapping curves.
  07_cost_of_urgency: execution cost relative to each family's own risk-neutral
     policy against the effective schedule parameter kappa_eff, putting both
     families on one urgency axis (no inverted axis).

Inputs (written by scripts/generate_ac_vs_ex_comparison_plots.py):
  results/AC_vs_EX_comparison/thesis_plots/ac_vs_ex_policy_summary.csv
  results/AC_vs_EX_comparison/thesis_plots/remaining_quantity_trajectories.csv

Outputs:
  results/AC_vs_EX_comparison/thesis_plots/06_schedule_comparison.{png,pdf}
  results/AC_vs_EX_comparison/thesis_plots/07_cost_of_urgency.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = REPO_ROOT / "results" / "AC_vs_EX_comparison" / "thesis_plots"

COLORS = {
    "ac": "#2563EB",
    "ex": "#D97706",
    "band": "#FDBA74",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "spine": "#334155",
    "zero": "#94A3B8",
}

TASK_SIZE = 600
N_STEPS = 64

# Learned-EX curves drawn individually; the saturated middle of the sweep
# (0.25..2 x rho*) is shown as one shaded band between its outermost curves.
EX_DRAWN = ["EX 0", "EX 1", "EX 4"]
EX_BAND = ("EX 0.25", "EX 2")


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
    ax.grid(True, axis="both")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.85)


def curve(trajectories: pd.DataFrame, policy_label: str) -> tuple[np.ndarray, np.ndarray]:
    part = trajectories[trajectories["policy_label"] == policy_label].sort_values("step")
    if part.empty:
        raise ValueError(f"No trajectory rows for policy {policy_label!r}")
    return part["step"].to_numpy(), part["remaining_quantity"].to_numpy()


def sequential_ramp(name: str, n: int, lo: float = 0.35, hi: float = 0.95) -> list:
    cmap = plt.get_cmap(name)
    return [cmap(lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


def plot_ac_panel(ax: plt.Axes, trajectories: pd.DataFrame, summary: pd.DataFrame) -> None:
    ac = summary[summary["family"] == "AC"].sort_values("risk_multiplier")
    colors = sequential_ramp("Blues", len(ac))
    for color, (_, row) in zip(colors, ac.iterrows()):
        x, y = curve(trajectories, row["policy_label"])
        label = f"risk {row['risk_multiplier']:g} ($\\kappa_T$={row['kappa_T_nominal']:.0f})"
        ax.plot(x, y, color=color, linewidth=2.0, label=label)
        ax.plot([row["mean_completion_step"]], [0.0], marker="o", color=color,
                markersize=5.0, markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.set_title("(a) Almgren–Chriss: a fixed, ever-earlier timetable",
                 loc="left", fontsize=9.8)
    ax.set_ylabel("Remaining quantity (shares)")
    ax.legend(loc="upper right", handlelength=1.6, title="increasing risk aversion")


def plot_ex_panel(ax: plt.Axes, trajectories: pd.DataFrame, summary: pd.DataFrame) -> None:
    ex = summary[summary["family"] == "Learned EX"].set_index("policy_label")

    steps, upper = curve(trajectories, EX_BAND[0])
    _, lower = curve(trajectories, EX_BAND[1])
    ax.fill_between(steps, lower, upper, color=COLORS["band"], alpha=0.45,
                    linewidth=0.0, zorder=1,
                    label="$\\rho_{\\mathrm{EX}}=0.25$–2$\\rho^\\star$"
                          " ($\\kappa_{\\mathrm{eff}}$ 2.3–2.7)")

    colors = {"EX 0": "#FDBA74", "EX 1": "#D97706", "EX 4": "#7C2D12"}
    nice = {"EX 0": "$\\rho_{\\mathrm{EX}}=0$", "EX 1": "$\\rho_{\\mathrm{EX}}=\\rho^\\star$",
            "EX 4": "$\\rho_{\\mathrm{EX}}=4\\rho^\\star$"}
    for policy in EX_DRAWN:
        row = ex.loc[policy]
        x, y = curve(trajectories, policy)
        label = f"{nice[policy]} ($\\kappa_{{\\mathrm{{eff}}}}$={row['kappa_eff']:.2f})"
        ax.plot(x, y, color=colors[policy], linewidth=2.0, linestyle="--", label=label,
                zorder=3)
        ax.plot([row["mean_completion_step"]], [0.0], marker="s", color=colors[policy],
                markersize=5.0, markeredgecolor="white", markeredgewidth=0.8, zorder=5)

    ax.set_title("(b) Learned agent: front-loaded at $\\rho_{\\mathrm{EX}}=0$, saturating mid-sweep",
                 loc="left", fontsize=9.8)
    ax.legend(loc="upper right", handlelength=1.6)


def plot_schedule_comparison(trajectories: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True)
    twap = np.linspace(TASK_SIZE, 0.0, N_STEPS + 1)
    for ax in axes:
        setup_axis(ax)
        ax.plot(np.arange(N_STEPS + 1), twap, color=COLORS["zero"], linewidth=1.0,
                linestyle=":", zorder=2)
        ax.set_xlim(0, N_STEPS)
        ax.set_ylim(-TASK_SIZE * 0.03, TASK_SIZE * 1.03)
        ax.set_xlabel("Decision step")
    plot_ac_panel(axes[0], trajectories, summary)
    plot_ex_panel(axes[1], trajectories, summary)
    fig.tight_layout(w_pad=2.0)
    return fig


def plot_cost_of_urgency(summary: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    setup_axis(ax)

    ac = summary[summary["family"] == "AC"].sort_values("kappa_eff")
    ex = summary[summary["family"] == "Learned EX"].sort_values("kappa_eff")
    ac_cost = 100.0 * (ac["relative_cost"] - 1.0)
    ex_cost = 100.0 * (ex["relative_cost"] - 1.0)

    ax.axhline(0.0, linestyle=":", linewidth=1.0, color=COLORS["zero"])
    ax.plot(ac["kappa_eff"], ac_cost, "-", color=COLORS["ac"], linewidth=1.6,
            alpha=0.45, zorder=2)
    ax.plot(ex["kappa_eff"], ex_cost, "-", color=COLORS["ex"], linewidth=1.6,
            alpha=0.45, zorder=2)
    ax.scatter(ac["kappa_eff"], ac_cost, marker="o", s=52, color=COLORS["ac"],
               facecolor="white", linewidth=1.6, label="AC schedule", zorder=4)
    ax.scatter(ex["kappa_eff"], ex_cost, marker="s", s=52, color=COLORS["ex"],
               facecolor="white", linewidth=1.6, label="Learned EX", zorder=4)

    ac_notes = {
        0.0: ("TWAP", (-4, 9), "right"),
        0.25: ("risk 0.25", (-8, 6), "right"),
        0.5: ("risk 0.5", (8, 0), "left"),
        1.0: ("risk 1", (-10, 2), "right"),
    }
    for _, row in ac.iterrows():
        note = ac_notes.get(round(float(row["risk_multiplier"]), 4))
        if note:
            text, offset, ha = note
            ax.annotate(text, (row["kappa_eff"], 100.0 * (row["relative_cost"] - 1.0)),
                        textcoords="offset points", xytext=offset, fontsize=8.0,
                        color=COLORS["ac"], ha=ha)
    ex_notes = {
        0.0: ("$\\rho_{\\mathrm{EX}}=0$", (0, -15), "center"),
        4.0: ("$\\rho_{\\mathrm{EX}}=4\\rho^\\star$", (6, -12), "left"),
    }
    for _, row in ex.iterrows():
        note = ex_notes.get(round(float(row["risk_multiplier"]), 4))
        if note:
            text, offset, ha = note
            ax.annotate(text, (row["kappa_eff"], 100.0 * (row["relative_cost"] - 1.0)),
                        textcoords="offset points", xytext=offset, fontsize=8.0,
                        color=COLORS["ex"], ha=ha)
    ax.annotate("$\\rho_{\\mathrm{EX}}=0.25$–$2\\rho^\\star$\n(cost within $\\pm 2\\%$)",
                (2.5, -1.6), textcoords="offset points", xytext=(14, -22),
                fontsize=8.0, color=COLORS["ex"], ha="left")

    ax.set_xlabel("Effective schedule parameter $\\kappa_{\\mathrm{eff}}$"
                  "  (larger = more front-loaded)")
    ax.set_ylabel("Execution cost vs own\nrisk-neutral policy (%)")
    ax.set_ylim(-4.5, 17.5)
    ax.set_title("Front-loading is cheaper for the learned agent", loc="left", fontsize=9.8)
    ax.legend(loc="upper left", handlelength=1.6)
    fig.tight_layout()
    return fig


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

    summary = pd.read_csv(PLOTS_DIR / "ac_vs_ex_policy_summary.csv")
    trajectories = pd.read_csv(PLOTS_DIR / "remaining_quantity_trajectories.csv")

    configure_style()
    figures = {
        "06_schedule_comparison": plot_schedule_comparison(trajectories, summary),
        "07_cost_of_urgency": plot_cost_of_urgency(summary),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for stem, fig in figures.items():
        for fmt in args.formats:
            out = args.out_dir / f"{stem}.{fmt}"
            fig.savefig(out, bbox_inches="tight")
            outputs.append(str(out.relative_to(REPO_ROOT)))
            print(f"wrote {out}")
        plt.close(fig)
    update_manifest(outputs)


if __name__ == "__main__":
    main()
