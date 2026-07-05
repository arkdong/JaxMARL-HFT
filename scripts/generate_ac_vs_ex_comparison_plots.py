#!/usr/bin/env python3
"""
Generate thesis-ready direct comparison plots for the Almgren-Chriss (AC)
deterministic execution schedule and the learned execution (EX) agent trained
under a sweep of quadratic remaining-inventory penalties rho_ex.

This is the execution-side counterpart of ``generate_as_vs_mm_comparison_plots.py``
(which compares Avellaneda-Stoikov quoting against the learned market maker), and
covers the execution half of thesis feedback #6: remaining-quantity trajectories
over time for the AC deterministic schedule versus the learned EX agent across
rho_ex.

Default inputs:
    results/AC/ac_for_rl_comparison.csv
        Per-episode AC test metrics (twap / ac_risk0p25 / ac_risk0p5 / ac_risk1).
    runs/exec_risk_sweep_all_test_24335903/results/exec_risk_sweep_all_test/
        exec_risk_sweep_all_test_episode_metrics.csv
        Per-episode learned-EX test-sweep metrics (rho0..rho4, combos BB/BL/LB/LL).

Outputs (results/AC_vs_EX_comparison/thesis_plots/):
    01_remaining_quantity_trajectories.png/pdf
    02_front_loading_vs_risk.png/pdf
    03_risk_cost_frontier.png/pdf
    04_ex_execution_style_decomposition.png/pdf
    05_distribution_comparison.png/pdf
    ac_vs_ex_policy_summary.csv
    remaining_quantity_trajectories.csv
    plot_manifest.json

Reconstruction notes
--------------------
Neither the AC comparison CSV nor the EX sweep CSV stores per-decision-step
remaining-quantity traces; both are per-episode aggregates. Two facts make an
honest remaining-quantity comparison possible:

* The AC schedule is *deterministic*. Its exact discrete lot schedule is
  reproduced here from the closed-form Almgren-Chriss holdings
  ``x_j = X sinh(kappa_T (1 - j/N)) / sinh(kappa_T)`` (TWAP linear at
  ``kappa_T = 0``) plus the same largest-remainder lot rounding used by the AC
  benchmark. This reconstruction reproduces the reported ``avg_sq_remaining`` and
  ``completion_step`` of every AC risk level exactly.

* The learned EX schedule is summarised through an *effective AC schedule*: the
  single ``kappa_eff`` whose average squared remaining inventory equals the
  learned agent's realised episode-mean ``mean_squared_remaining_qty`` -- exactly
  the quantity the rho_ex penalty acts on. Applied to the AC risk levels this
  inversion recovers their nominal ``kappa_T`` within a few percent (it is
  mildly biased upward near TWAP because of lot discreteness and early
  completion), so ``kappa_eff`` is a faithful, apples-to-apples "urgency" summary
  of the learned schedule.
"""

from __future__ import annotations

import argparse
import json
import math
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
from matplotlib.ticker import PercentFormatter  # noqa: E402


DEFAULT_AC_EPISODES = Path("results/AC/ac_for_rl_comparison.csv")
DEFAULT_EX_EPISODES = Path(
    "runs/exec_risk_sweep_all_test_24335903/results/exec_risk_sweep_all_test/"
    "exec_risk_sweep_all_test_episode_metrics.csv"
)
DEFAULT_OUT_DIR = Path("results/AC_vs_EX_comparison/thesis_plots")

# Task constants (AMZN execution task; see CLAUDE.md). Overridden from the data
# where a per-episode value is available.
TASK_SIZE = 600
N_STEPS = 64
LOT_SIZE = 10

# Learned-EX rho_ex sweep labels -> multiple of the calibrated rho_ex* anchor.
# NB: the execution sweep uses 0.25 as its smallest non-zero multiplier (the
# market-making sweep uses 0.1); there is no rho0p1 checkpoint on the EX side.
RHO_EX_MULTIPLIERS = {
    "rho0": 0.0,
    "rho0p25": 0.25,
    "rho0p5": 0.5,
    "rho0p75": 0.75,
    "rho1": 1.0,
    "rho2": 2.0,
    "rho4": 4.0,
}
RHO_EX_ORDER = tuple(RHO_EX_MULTIPLIERS.keys())
RHO_EX_TICK_LABELS = {
    "rho0": "0",
    "rho0p25": "0.25",
    "rho0p5": "0.5",
    "rho0p75": "0.75",
    "rho1": "1",
    "rho2": "2",
    "rho4": "4",
}

# AC risk-aversion labels -> normalized risk multiplier (kappa_T = 8 * risk).
AC_RISK_LABELS = {
    "risk0": "0",
    "risk0p25": "0.25",
    "risk0p5": "0.5",
    "risk1": "1",
}
AC_RISK_ORDER = ("risk0", "risk0p25", "risk0p5", "risk1")

# EX execution price-placement action rates (partition summing to 1 per step).
EX_STYLE_COMPONENTS = (
    ("near_touch_rate", "near touch (marketable)", "#DC2626"),
    ("mid_rate", "mid", "#D97706"),
    ("far_touch_rate", "far touch", "#CA8A04"),
    ("passive_price_rate", "passive (deep)", "#2563EB"),
    ("no_trade_rate_ex", "no trade", "#334155"),
)

SELECTED_DISTRIBUTION_POLICIES = (
    "AC risk 0",
    "AC risk 1",
    "EX 0",
    "EX 0.5",
    "EX 1",
    "EX 4",
)

COLORS = {
    "ac": "#2563EB",
    "ex": "#D97706",
    "baseline": "#334155",
    "green": "#059669",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "gold": "#CA8A04",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "spine": "#334155",
    "zero": "#94A3B8",
    "white": "#FFFFFF",
}

FAMILY_COLORS = {"AC": COLORS["ac"], "Learned EX": COLORS["ex"]}
FAMILY_MARKERS = {"AC": "o", "Learned EX": "s"}

AC_EPISODE_COLUMNS = (
    "strategy",
    "risk_aversion",
    "risk_aversion_label",
    "kappa_T",
    "task_size",
    "n_steps",
    "lot_size",
    "avg_sq_remaining",
    "completion_step",
    "half_completion_step",
    "completion_rate",
    "unfinished",
    "executed_quantity",
    "slippage_ticks_per_share",
    "slippage_per_share_task",
    "aggressive_ratio",
)
EX_EPISODE_COLUMNS = (
    "restore_run",
    "combo",
    "env_index",
    "rho_ex",
    "mean_squared_remaining_qty",
    "final_quant_left_before_terminal",
    "completion_step",
    "completion_rate",
    "mean_slippage",
    "near_touch_rate",
    "mid_rate",
    "far_touch_rate",
    "passive_price_rate",
    "no_trade_rate_ex",
)


# --------------------------------------------------------------------------- #
# Argument parsing / styling helpers (mirrors the AS-vs-MM script).
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate direct AC-vs-learned-EX thesis comparison plots.",
    )
    parser.add_argument("--ac-episodes", type=Path, default=DEFAULT_AC_EPISODES)
    parser.add_argument("--ex-episodes", type=Path, default=DEFAULT_EX_EPISODES)
    parser.add_argument("--combo", default="LL", help="Learned-EX agent pairing to use (default LL).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--max-boxplot-points", type=int, default=6000)
    parser.add_argument("--random-seed", type=int, default=7)
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (7.0, 4.35),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 11.0,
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
            "legend.fontsize": 8.7,
            "legend.frameon": False,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def setup_axis(ax: plt.Axes, *, xgrid: bool = False) -> None:
    ax.grid(True, axis="both" if xgrid else "y")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3.5, width=0.8, color=COLORS["spine"])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["spine"])
        ax.spines[spine].set_linewidth(0.85)


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required file is empty: {path}")


def read_csv_required(path: Path) -> pd.DataFrame:
    require_file(path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV has no rows: {path}")
    return df


def validate_columns(df: pd.DataFrame, required: Sequence[str], *, source: str | Path) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def coerce_numeric(df: pd.DataFrame, skip: Iterable[str] = ()) -> pd.DataFrame:
    out = df.copy()
    skip_set = set(skip)
    for col in out.columns:
        if col in skip_set:
            continue
        try:
            out[col] = pd.to_numeric(out[col])
        except (TypeError, ValueError):
            pass
    return out


def sequential_ramp(name: str, n: int, *, lo: float = 0.32, hi: float = 0.95) -> list:
    cmap = plt.get_cmap(name)
    if n <= 1:
        return [cmap(hi)]
    return [cmap(lo + (hi - lo) * i / (n - 1)) for i in range(n)]


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, formats: Sequence[str], dpi: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        written.append(str(path))
    plt.close(fig)
    return written


# --------------------------------------------------------------------------- #
# Almgren-Chriss deterministic schedule (self-contained; validated to reproduce
# the reported AC avg_sq_remaining / completion_step exactly).
# --------------------------------------------------------------------------- #
def ac_holdings(task_size: int, n_steps: int, kappa_T: float) -> np.ndarray:
    """Continuous AC holdings x_0..x_N with x_0=X, x_N=0 (TWAP linear at kappa_T=0)."""
    X = float(task_size)
    N = int(n_steps)
    if kappa_T < 0:
        raise ValueError("kappa_T must be non-negative")
    if abs(kappa_T) < 1e-12:
        return np.linspace(X, 0.0, N + 1)
    u = np.arange(N + 1, dtype=float) / float(N)
    holdings = X * np.sinh(float(kappa_T) * (1.0 - u)) / math.sinh(float(kappa_T))
    holdings[0] = X
    holdings[-1] = 0.0
    return holdings


def _largest_remainder_allocation(raw: np.ndarray, total: int) -> np.ndarray:
    raw = np.maximum(np.asarray(raw, dtype=float), 0.0)
    raw_sum = raw.sum()
    if raw_sum <= 0:
        out = np.zeros_like(raw, dtype=int)
        out[-1] = total
        return out
    scaled = raw * (total / raw_sum)
    floors = np.floor(scaled).astype(int)
    remainder = int(total - floors.sum())
    if remainder > 0:
        order = np.argsort(-(scaled - floors), kind="stable")
        floors[order[:remainder]] += 1
    elif remainder < 0:
        order = np.argsort(scaled - floors, kind="stable")
        need = -remainder
        for idx in order:
            take = min(need, floors[idx])
            floors[idx] -= take
            need -= take
            if need == 0:
                break
    return floors


def ac_schedule(task_size: int, n_steps: int, kappa_T: float, lot_size: int = 1) -> np.ndarray:
    """Integer per-step trade sizes summing to task_size (lot-aware, matches ac_benchmark)."""
    holdings = ac_holdings(task_size, n_steps, kappa_T)
    raw = np.maximum(holdings[:-1] - holdings[1:], 0.0)
    if lot_size == 1:
        return _largest_remainder_allocation(raw, int(task_size))
    full_lots = int(task_size) // int(lot_size)
    residual = int(task_size) - full_lots * int(lot_size)
    lot_schedule = _largest_remainder_allocation(raw / float(lot_size), full_lots)
    shares = lot_schedule.astype(int) * int(lot_size)
    shares[-1] += residual
    return shares


def ac_remaining_path(task_size: int, n_steps: int, kappa_T: float, lot_size: int) -> np.ndarray:
    """True deterministic remaining-quantity path r_0..r_N (r_0=X, r_N=0)."""
    sched = ac_schedule(task_size, n_steps, kappa_T, lot_size)
    remaining_after = float(task_size) - np.cumsum(sched.astype(float))
    return np.concatenate([[float(task_size)], remaining_after])


def continuous_mean_sq_remaining(task_size: int, n_steps: int, kappa_T: float) -> float:
    """Mean over the N post-step remainings of squared remaining, continuous schedule.

    Matches the ``avg_sq_remaining`` convention (mean of remaining-after-step**2).
    """
    holdings = ac_holdings(task_size, n_steps, kappa_T)
    return float(np.mean(holdings[1:] ** 2))


def fit_effective_kappa(
    mean_sq_remaining: float,
    *,
    task_size: int,
    n_steps: int,
    kappa_hi: float = 25.0,
) -> float:
    """Invert continuous mean-squared-remaining -> effective kappa (monotone decreasing)."""
    if not np.isfinite(mean_sq_remaining):
        return float("nan")
    m_lo = continuous_mean_sq_remaining(task_size, n_steps, 0.0)  # largest (TWAP)
    m_hi = continuous_mean_sq_remaining(task_size, n_steps, kappa_hi)  # smallest
    if mean_sq_remaining >= m_lo:
        return 0.0
    if mean_sq_remaining <= m_hi:
        return float(kappa_hi)
    lo, hi = 0.0, kappa_hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if continuous_mean_sq_remaining(task_size, n_steps, mid) > mean_sq_remaining:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# Data preparation.
# --------------------------------------------------------------------------- #
def _first_int(series: pd.Series, default: int) -> int:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return default
    return int(round(float(values.mode().iloc[0])))


def ac_display_label(risk_label: str) -> str:
    return f"AC risk {AC_RISK_LABELS.get(risk_label, risk_label.replace('risk', ''))}"


def ex_display_label(rho_label: str) -> str:
    return f"EX {RHO_EX_TICK_LABELS.get(rho_label, rho_label.replace('rho', ''))}"


def prepare_ac(ac_episodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (per-policy AC summary, per-episode AC frame, task constants)."""
    validate_columns(ac_episodes, AC_EPISODE_COLUMNS, source="AC episodes")
    df = coerce_numeric(
        ac_episodes,
        skip=("strategy", "risk_aversion_label", "direction", "split", "date",
              "episode_id", "episode_key", "data_format", "local_episode_id"),
    )
    df = df[df["risk_aversion_label"].astype(str).isin(AC_RISK_LABELS)].copy()
    if df.empty:
        raise ValueError("AC episodes did not contain any known risk_aversion_label.")

    task_size = _first_int(df["task_size"], TASK_SIZE)
    n_steps = _first_int(df["n_steps"], N_STEPS)
    lot_size = _first_int(df["lot_size"], LOT_SIZE)
    consts = {"task_size": task_size, "n_steps": n_steps, "lot_size": lot_size}

    df["risk_label"] = df["risk_aversion_label"].astype(str)
    df["risk_position"] = df["risk_label"].map({lbl: i for i, lbl in enumerate(AC_RISK_ORDER)})
    df["final_remaining"] = (df["task_size"].astype(float) - df["executed_quantity"].astype(float)).clip(lower=0.0)

    rows: list[dict[str, object]] = []
    for risk_label in AC_RISK_ORDER:
        part = df[df["risk_label"].eq(risk_label)]
        if part.empty:
            continue
        kappa_T = float(part["kappa_T"].iloc[0])
        risk_mult = float(part["risk_aversion"].iloc[0])
        mean_avg_sq = float(part["avg_sq_remaining"].mean())
        native_cost = float(part["slippage_ticks_per_share"].mean())
        rows.append(
            {
                "policy_id": f"ac_{risk_label}",
                "policy_label": ac_display_label(risk_label),
                "family": "AC",
                "risk_label": risk_label,
                "risk_multiplier": risk_mult,
                "kappa_T_nominal": kappa_T,
                "kappa_eff": fit_effective_kappa(mean_avg_sq, task_size=task_size, n_steps=n_steps),
                "mean_avg_sq_remaining": mean_avg_sq,
                "mean_completion_step": float(part["completion_step"].mean()),
                "mean_half_completion_step": float(part["half_completion_step"].mean()),
                "completion_rate": float(part["completion_rate"].mean()),
                "mean_final_remaining": float(part["final_remaining"].mean()),
                "native_cost": native_cost,
                "native_cost_label": "slippage (ticks/share)",
                "aggressive_ratio": float(part["aggressive_ratio"].mean()),
                "episodes": int(len(part)),
            }
        )
    summary = pd.DataFrame(rows).sort_values("risk_multiplier").reset_index(drop=True)
    return summary, df, consts


def prepare_ex(ex_episodes: pd.DataFrame, *, combo: str, consts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-policy EX summary, per-episode EX frame) for the chosen combo."""
    validate_columns(ex_episodes, EX_EPISODE_COLUMNS, source="EX episodes")
    df = coerce_numeric(
        ex_episodes,
        skip=("restore_project", "restore_run", "combo", "source_summary_json", "source_episode_csv"),
    )
    df["rho_label"] = df["restore_run"].astype(str)
    df = df[(df["combo"].astype(str) == combo) & df["rho_label"].isin(RHO_EX_MULTIPLIERS)].copy()
    if df.empty:
        raise ValueError(f"No EX episode rows found for combo={combo!r}.")
    df["rho_multiplier"] = df["rho_label"].map(RHO_EX_MULTIPLIERS).astype(float)
    df["rho_position"] = df["rho_label"].map({lbl: i for i, lbl in enumerate(RHO_EX_ORDER)})
    df = df.sort_values(["rho_position", "env_index"]).reset_index(drop=True)

    task_size = consts["task_size"]
    n_steps = consts["n_steps"]

    rows: list[dict[str, object]] = []
    for rho_label in RHO_EX_ORDER:
        part = df[df["rho_label"].eq(rho_label)]
        if part.empty:
            continue
        mean_avg_sq = float(part["mean_squared_remaining_qty"].mean())
        native_cost = float(part["mean_slippage"].mean())
        style = {key: float(part[key].mean()) for key, _label, _c in EX_STYLE_COMPONENTS}
        rows.append(
            {
                "policy_id": f"ex_{rho_label}",
                "policy_label": ex_display_label(rho_label),
                "family": "Learned EX",
                "risk_label": rho_label,
                "risk_multiplier": float(part["rho_multiplier"].iloc[0]),
                "rho_ex": float(part["rho_ex"].iloc[0]),
                "kappa_T_nominal": np.nan,
                "kappa_eff": fit_effective_kappa(mean_avg_sq, task_size=task_size, n_steps=n_steps),
                "mean_avg_sq_remaining": mean_avg_sq,
                "mean_completion_step": float(part["completion_step"].mean()),
                "mean_half_completion_step": np.nan,
                "completion_rate": float(part["completion_rate"].mean()),
                "mean_final_remaining": float(part["final_quant_left_before_terminal"].mean()),
                "native_cost": native_cost,
                "native_cost_label": "mean slippage (direction-normalised)",
                "aggressive_ratio": np.nan,
                "episodes": int(len(part)),
                **{f"style_{key}": val for key, val in style.items()},
            }
        )
    summary = pd.DataFrame(rows).sort_values("risk_multiplier").reset_index(drop=True)
    return summary, df


def add_relative_cost(summary: pd.DataFrame) -> pd.DataFrame:
    """Add within-family relative execution cost (vs the risk-neutral policy)."""
    out = summary.copy()
    out["relative_cost"] = np.nan
    for family, part in out.groupby("family", sort=False):
        base = part[np.isclose(part["risk_multiplier"].astype(float), 0.0)]
        if base.empty:
            continue
        base_cost = float(base.iloc[0]["native_cost"])
        if base_cost == 0 or not np.isfinite(base_cost):
            continue
        out.loc[part.index, "relative_cost"] = part["native_cost"].astype(float) / base_cost
    return out


def build_trajectories(
    ac_summary: pd.DataFrame,
    ex_summary: pd.DataFrame,
    *,
    consts: dict,
) -> pd.DataFrame:
    """Long-format remaining-quantity trajectories for AC (exact) and EX (effective)."""
    task_size = consts["task_size"]
    n_steps = consts["n_steps"]
    lot_size = consts["lot_size"]
    steps = np.arange(n_steps + 1)

    rows: list[pd.DataFrame] = []
    for _, row in ac_summary.iterrows():
        remaining = ac_remaining_path(task_size, n_steps, float(row["kappa_T_nominal"]), lot_size)
        rows.append(
            pd.DataFrame(
                {
                    "family": "AC",
                    "policy_label": row["policy_label"],
                    "risk_label": row["risk_label"],
                    "risk_multiplier": float(row["risk_multiplier"]),
                    "kappa": float(row["kappa_T_nominal"]),
                    "schedule_kind": "deterministic",
                    "step": steps,
                    "remaining_quantity": remaining,
                }
            )
        )
    for _, row in ex_summary.iterrows():
        remaining = ac_holdings(task_size, n_steps, float(row["kappa_eff"]))
        rows.append(
            pd.DataFrame(
                {
                    "family": "Learned EX",
                    "policy_label": row["policy_label"],
                    "risk_label": row["risk_label"],
                    "risk_multiplier": float(row["risk_multiplier"]),
                    "kappa": float(row["kappa_eff"]),
                    "schedule_kind": "effective (matched to mean squared remaining)",
                    "step": steps,
                    "remaining_quantity": remaining,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Figures.
# --------------------------------------------------------------------------- #
def plot_remaining_trajectories(
    trajectories: pd.DataFrame,
    ac_summary: pd.DataFrame,
    ex_summary: pd.DataFrame,
    consts: dict,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    task_size = consts["task_size"]
    n_steps = consts["n_steps"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), sharey=True)

    ac_labels = list(ac_summary["policy_label"])
    ac_colors = sequential_ramp("Blues", len(ac_labels))
    ex_labels = list(ex_summary["policy_label"])
    ex_colors = sequential_ramp("Oranges", len(ex_labels))

    # Left panel: AC deterministic schedules.
    ax = axes[0]
    for color, (_, row) in zip(ac_colors, ac_summary.iterrows()):
        traj = trajectories[
            trajectories["family"].eq("AC") & trajectories["policy_label"].eq(row["policy_label"])
        ]
        ax.plot(traj["step"], traj["remaining_quantity"], color=color, linewidth=2.0,
                label=f"{row['policy_label']} ($\\kappa_T$={row['kappa_T_nominal']:.0f})")
        comp = float(row["mean_completion_step"])
        ax.plot([comp], [0.0], marker="o", color=color, markersize=5.5,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.set_title("Almgren–Chriss deterministic schedule")
    ax.set_xlabel("Decision step")
    ax.set_ylabel("Remaining quantity (shares)")
    ax.legend(loc="upper right", handlelength=1.5, title="increasing risk aversion →")

    # Right panel: learned-EX effective schedules.
    ax = axes[1]
    for color, (_, row) in zip(ex_colors, ex_summary.iterrows()):
        traj = trajectories[
            trajectories["family"].eq("Learned EX") & trajectories["policy_label"].eq(row["policy_label"])
        ]
        ax.plot(traj["step"], traj["remaining_quantity"], color=color, linewidth=2.0, linestyle="--",
                label=f"{row['policy_label']} ($\\kappa_{{eff}}$={row['kappa_eff']:.2f})")
        comp = float(row["mean_completion_step"])
        ax.plot([comp], [0.0], marker="s", color=color, markersize=5.5,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.set_title("Learned execution agent (effective schedule)")
    ax.set_xlabel("Decision step")
    ax.legend(loc="upper right", handlelength=1.5, title="increasing $\\rho_{EX}$ →", ncol=1)

    # Shared reference: TWAP straight line on both panels.
    twap = np.linspace(task_size, 0.0, n_steps + 1)
    for ax in axes:
        ax.plot(np.arange(n_steps + 1), twap, color=COLORS["zero"], linewidth=1.0,
                linestyle=":", zorder=1)
        ax.set_xlim(0, n_steps)
        ax.set_ylim(-task_size * 0.03, task_size * 1.03)
        setup_axis(ax, xgrid=True)

    fig.suptitle(
        "Remaining-quantity trajectories: deterministic AC schedule vs learned EX agent",
        y=1.01, fontsize=11.6, fontweight="semibold",
    )
    fig.text(
        0.5, -0.02,
        "Dotted line: TWAP reference. Markers: mean full-liquidation step. "
        "EX curves are effective AC schedules matched to realised mean squared remaining inventory.",
        ha="center", fontsize=8.0, color=COLORS["muted"],
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "01_remaining_quantity_trajectories", formats, dpi)


def plot_front_loading_vs_risk(
    ac_summary: pd.DataFrame,
    ex_summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    panels = [
        (axes[0], ac_summary, "AC", "AC risk aversion", COLORS["ac"]),
        (axes[1], ex_summary, "Learned EX", "$\\rho_{EX} / \\rho^{*}_{EX}$", COLORS["ex"]),
    ]
    for ax, summary, family, xlabel, color in panels:
        x = summary["risk_multiplier"].astype(float).to_numpy()
        completion = summary["mean_completion_step"].astype(float).to_numpy()
        ax.plot(x, completion, marker=FAMILY_MARKERS[family], color=color, markerfacecolor="white",
                markeredgewidth=1.7, linewidth=2.0, label="mean completion step")
        if family == "AC":
            half = summary["mean_half_completion_step"].astype(float).to_numpy()
            ax.plot(x, half, marker="^", color=COLORS["purple"], markerfacecolor="white",
                    markeredgewidth=1.4, linewidth=1.5, linestyle="--", label="mean half-completion step")
        ax.set_title(family)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 66)
        setup_axis(ax, xgrid=True)

        ax2 = ax.twinx()
        ax2.plot(x, summary["mean_avg_sq_remaining"].astype(float), marker="o", linestyle=":",
                 color=COLORS["green"], markerfacecolor="white", markeredgewidth=1.3,
                 linewidth=1.5, label="mean squared remaining")
        ax2.set_ylim(0, 120000)
        ax2.tick_params(axis="y", colors=COLORS["green"])
        ax2.spines["right"].set_color(COLORS["green"])
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_linewidth(0.85)
        if family == "Learned EX":
            ax2.set_ylabel("Mean squared remaining inventory", color=COLORS["green"])

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", handlelength=1.6)

    axes[0].set_ylabel("Decision step")
    fig.suptitle("Execution front-loading intensifies with risk aversion", y=1.02,
                 fontsize=11.4, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir, "02_front_loading_vs_risk", formats, dpi)


def plot_risk_cost_frontier(
    policy_summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    # Annotate a curated subset per family: all AC points, and only the EX
    # endpoints/anchor (0, 0.5, 1, 4) since the learned response saturates and
    # its 0.25/0.75/2 points pile up on top of each other.
    annotate_labels = {"AC risk 0", "AC risk 0.25", "AC risk 0.5", "AC risk 1",
                       "EX 0", "EX 0.5", "EX 1", "EX 4"}
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    for family in ("AC", "Learned EX"):
        part = policy_summary[policy_summary["family"].eq(family)].sort_values("risk_multiplier")
        if part.empty:
            continue
        color = FAMILY_COLORS[family]
        ax.plot(part["mean_avg_sq_remaining"], part["relative_cost"], color=color,
                linewidth=1.5, alpha=0.5, zorder=1)
        ax.scatter(part["mean_avg_sq_remaining"], part["relative_cost"], s=70,
                   marker=FAMILY_MARKERS[family], color=color, edgecolor="white",
                   linewidth=0.9, label=family, zorder=3)
        for _, row in part.iterrows():
            if str(row["policy_label"]) not in annotate_labels:
                continue
            ax.annotate(
                str(row["policy_label"]).replace("AC risk ", "r=").replace("EX ", "ρ="),
                (float(row["mean_avg_sq_remaining"]), float(row["relative_cost"])),
                xytext=(5, 6), textcoords="offset points", fontsize=7.8, color=COLORS["muted"],
            )

    ax.axhline(1.0, linestyle=":", linewidth=0.95, color=COLORS["zero"])
    ax.set_title("Execution cost–inventory-risk frontier")
    ax.set_xlabel("Mean squared remaining inventory  (lower = faster liquidation)")
    ax.set_ylabel("Relative execution cost\n(vs own risk-neutral policy)")
    ax.invert_xaxis()  # faster (less inventory risk) to the right
    setup_axis(ax, xgrid=True)
    ax.legend(loc="upper left", handlelength=1.3)
    fig.text(
        0.5, -0.03,
        "x-axis inverted: more aggressive execution to the right. Cost is normalised within each "
        "family; AC and EX use different absolute slippage definitions.",
        ha="center", fontsize=8.0, color=COLORS["muted"],
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "03_risk_cost_frontier", formats, dpi)


def plot_ex_style_decomposition(
    ex_summary: pd.DataFrame,
    ac_summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    x = np.arange(len(ex_summary))
    bottom = np.zeros(len(ex_summary))
    for key, label, color in EX_STYLE_COMPONENTS:
        values = ex_summary[f"style_{key}"].astype(float).to_numpy()
        ax.bar(x, values, bottom=bottom, color=color, edgecolor="white", linewidth=0.7,
               alpha=0.85, label=label)
        bottom = bottom + values

    ax.set_title("Learned-EX order-placement mix across $\\rho_{EX}$", pad=8)
    ax.set_ylabel("Mean per-step action rate")
    ax.set_xlabel("$\\rho_{EX} / \\rho^{*}_{EX}$")
    ax.set_xticks(x)
    ax.set_xticklabels([RHO_EX_TICK_LABELS.get(lbl, lbl) for lbl in ex_summary["risk_label"]])
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    setup_axis(ax)
    ac_aggr = float(ac_summary["aggressive_ratio"].mean()) if not ac_summary.empty else float("nan")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=5, handlelength=1.2, columnspacing=1.1)
    ax.annotate(
        f"AC reference: aggressive_ratio = {ac_aggr:.2f}\n(pure marketable schedule; only the "
        "timing knob $\\kappa_T$ varies)",
        xy=(0.015, 0.03), xycoords="axes fraction", fontsize=8.2, color=COLORS["muted"], va="bottom",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return save_figure(fig, out_dir, "04_ex_execution_style_decomposition", formats, dpi)


def build_distribution_frame(
    ac_df: pd.DataFrame,
    ex_df: pd.DataFrame,
    *,
    max_points_per_policy: int,
    random_seed: int,
) -> pd.DataFrame:
    ac_selected = {"risk0": "AC risk 0", "risk1": "AC risk 1"}
    ex_selected = {"rho0": "EX 0", "rho0p5": "EX 0.5", "rho1": "EX 1", "rho4": "EX 4"}

    rows: list[pd.DataFrame] = []
    for risk_label, label in ac_selected.items():
        part = ac_df[ac_df["risk_label"].eq(risk_label)].copy()
        if part.empty:
            continue
        rows.append(pd.DataFrame({
            "policy_label": label,
            "family": "AC",
            "avg_sq_remaining": part["avg_sq_remaining"].astype(float).to_numpy(),
            "completion_step": part["completion_step"].astype(float).to_numpy(),
            "final_remaining": part["final_remaining"].astype(float).to_numpy(),
        }))
    for rho_label, label in ex_selected.items():
        part = ex_df[ex_df["rho_label"].eq(rho_label)].copy()
        if part.empty:
            continue
        rows.append(pd.DataFrame({
            "policy_label": label,
            "family": "Learned EX",
            "avg_sq_remaining": part["mean_squared_remaining_qty"].astype(float).to_numpy(),
            "completion_step": part["completion_step"].astype(float).to_numpy(),
            "final_remaining": part["final_quant_left_before_terminal"].astype(float).to_numpy(),
        }))
    if not rows:
        raise ValueError("No rows available for distribution comparison.")
    out = pd.concat(rows, ignore_index=True)
    order = [lbl for lbl in SELECTED_DISTRIBUTION_POLICIES if lbl in set(out["policy_label"])]
    out["policy_label"] = pd.Categorical(out["policy_label"], categories=order, ordered=True)
    out = out.dropna(subset=["policy_label"]).sort_values("policy_label").reset_index(drop=True)

    if max_points_per_policy > 0:
        sampled = []
        for _, part in out.groupby("policy_label", observed=True, sort=False):
            if len(part) > max_points_per_policy:
                sampled.append(part.sample(n=max_points_per_policy, random_state=random_seed))
            else:
                sampled.append(part)
        out = pd.concat(sampled, ignore_index=True)
    return out


def plot_distribution_comparison(
    distribution: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    metrics = [
        ("avg_sq_remaining", "Average squared remaining inventory"),
        ("completion_step", "Full-liquidation step"),
        ("final_remaining", "Final remaining quantity (shares)"),
    ]
    labels = [str(lbl) for lbl in distribution["policy_label"].cat.categories]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    for ax, (col, title) in zip(axes, metrics):
        data = []
        for lbl in labels:
            arr = distribution.loc[distribution["policy_label"].astype(str).eq(lbl), col].astype(float).to_numpy()
            arr = arr[np.isfinite(arr)]  # boxplot propagates NaN into its stats; drop non-finite
            data.append(arr)
        box = ax.boxplot(
            data, tick_labels=labels, showmeans=True, showfliers=False, whis=(5, 95),
            patch_artist=True,
            medianprops={"color": COLORS["text"], "linewidth": 1.1},
            meanprops={"marker": "D", "markerfacecolor": COLORS["gold"],
                       "markeredgecolor": "white", "markersize": 4.0},
        )
        for patch, lbl in zip(box["boxes"], labels):
            family = str(distribution.loc[distribution["policy_label"].astype(str).eq(lbl), "family"].iloc[0])
            patch.set_facecolor(FAMILY_COLORS.get(family, COLORS["muted"]))
            patch.set_alpha(0.23)
            patch.set_edgecolor(FAMILY_COLORS.get(family, COLORS["muted"]))
            patch.set_linewidth(1.0)
        for item in box["whiskers"] + box["caps"]:
            item.set_color(COLORS["muted"])
            item.set_linewidth(0.85)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=40)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        setup_axis(ax)

    fig.suptitle("Distributional comparison of selected policies (AC deterministic vs learned EX)",
                 y=1.02, fontsize=11.2, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir, "05_distribution_comparison", formats, dpi)


# --------------------------------------------------------------------------- #
# Manifest.
# --------------------------------------------------------------------------- #
def write_manifest(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    consts: dict,
    generated_files: Sequence[str],
    policy_summary_csv: Path,
    trajectories_csv: Path,
    policy_summary: pd.DataFrame,
    trajectories: pd.DataFrame,
    ac_summary: pd.DataFrame,
) -> Path:
    # Method validation: fitting the effective-kappa inverse to each AC risk
    # level's own avg_sq_remaining should approximately recover its nominal kappa_T.
    kappa_check = [
        {
            "risk_label": str(r["risk_label"]),
            "kappa_T_nominal": float(r["kappa_T_nominal"]),
            "kappa_eff_recovered": float(r["kappa_eff"]),
        }
        for _, r in ac_summary.iterrows()
    ]
    manifest = {
        "schema_version": 1,
        "purpose": "ac_vs_learned_ex_comparison_plots",
        "combo": args.combo,
        "task_constants": consts,
        "inputs": {
            "ac_episodes": str(args.ac_episodes),
            "ex_episodes": str(args.ex_episodes),
        },
        "outputs": list(generated_files),
        "tables": {
            "policy_summary": str(policy_summary_csv),
            "remaining_quantity_trajectories": str(trajectories_csv),
        },
        "policy_count": int(len(policy_summary)),
        "trajectory_rows": int(len(trajectories)),
        "effective_kappa_validation": kappa_check,
        "notes": [
            "AC remaining-quantity curves are the exact deterministic discrete lot schedule "
            "(closed-form Almgren-Chriss holdings + largest-remainder lot rounding); this "
            "reproduces the reported avg_sq_remaining and completion_step of every AC risk level.",
            "Learned-EX per-step remaining-quantity traces are not stored in the sweep artifacts, "
            "so each EX curve is an 'effective AC schedule': the kappa_eff whose average squared "
            "remaining inventory matches the learned agent's realised episode-mean "
            "mean_squared_remaining_qty (exactly the quantity the rho_ex penalty acts on).",
            "The effective-kappa inversion applied to the AC risk levels recovers their nominal "
            "kappa_T within a few percent (mild upward bias near TWAP from lot discreteness and "
            "early completion); see effective_kappa_validation.",
            "Markers on figure 01 show each policy's empirical mean full-liquidation step "
            "(completion_step), which is independent of the reconstructed curve shape.",
            "The cost-risk frontier normalises execution cost within each family versus its own "
            "risk-neutral policy: AC cost is slippage in ticks/share, EX cost is the "
            "direction-normalised mean slippage, which are not identical absolute definitions.",
            "The learned EX agent front-loads more than TWAP even at rho_ex=0 (kappa_eff > 0), "
            "because the base execution reward already penalises leftover inventory via the "
            "terminal doom fill.",
        ],
    }
    path = out_dir / "plot_manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return path


def run(args: argparse.Namespace) -> dict[str, object]:
    configure_style()

    ac_episodes = read_csv_required(args.ac_episodes)
    ex_episodes = read_csv_required(args.ex_episodes)

    ac_summary, ac_df, consts = prepare_ac(ac_episodes)
    ex_summary, ex_df = prepare_ex(ex_episodes, combo=args.combo, consts=consts)

    common_cols = [
        "policy_id", "policy_label", "family", "risk_label", "risk_multiplier",
        "kappa_T_nominal", "kappa_eff", "mean_avg_sq_remaining", "mean_completion_step",
        "mean_half_completion_step", "completion_rate", "mean_final_remaining",
        "native_cost", "native_cost_label", "aggressive_ratio", "episodes",
    ]
    policy_summary = pd.concat(
        [ac_summary[common_cols], ex_summary[common_cols]], ignore_index=True
    )
    policy_summary = add_relative_cost(policy_summary)

    trajectories = build_trajectories(ac_summary, ex_summary, consts=consts)
    distribution = build_distribution_frame(
        ac_df, ex_df,
        max_points_per_policy=int(args.max_boxplot_points),
        random_seed=int(args.random_seed),
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_summary_csv = out_dir / "ac_vs_ex_policy_summary.csv"
    trajectories_csv = out_dir / "remaining_quantity_trajectories.csv"
    policy_summary.to_csv(policy_summary_csv, index=False)
    trajectories.to_csv(trajectories_csv, index=False)

    generated_files: list[str] = []
    generated_files.extend(
        plot_remaining_trajectories(trajectories, ac_summary, ex_summary, consts, out_dir, args.formats, args.dpi)
    )
    generated_files.extend(
        plot_front_loading_vs_risk(ac_summary, ex_summary, out_dir, args.formats, args.dpi)
    )
    generated_files.extend(
        plot_risk_cost_frontier(policy_summary, out_dir, args.formats, args.dpi)
    )
    generated_files.extend(
        plot_ex_style_decomposition(ex_summary, ac_summary, out_dir, args.formats, args.dpi)
    )
    generated_files.extend(
        plot_distribution_comparison(distribution, out_dir, args.formats, args.dpi)
    )

    manifest_path = write_manifest(
        out_dir,
        args=args,
        consts=consts,
        generated_files=generated_files,
        policy_summary_csv=policy_summary_csv,
        trajectories_csv=trajectories_csv,
        policy_summary=policy_summary,
        trajectories=trajectories,
        ac_summary=ac_summary,
    )

    return {
        "policy_summary": policy_summary,
        "trajectories": trajectories,
        "distribution": distribution,
        "generated_files": generated_files,
        "policy_summary_csv": policy_summary_csv,
        "trajectories_csv": trajectories_csv,
        "manifest": manifest_path,
    }


def main() -> None:
    args = parse_args()
    result = run(args)
    print(f"Wrote {len(result['generated_files'])} figure files to {args.out_dir}")
    print(f"Wrote policy summary CSV: {result['policy_summary_csv']}")
    print(f"Wrote trajectories CSV: {result['trajectories_csv']}")
    print(f"Wrote manifest: {result['manifest']}")


if __name__ == "__main__":
    main()
