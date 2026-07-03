#!/usr/bin/env python3
"""
Generate thesis-ready direct comparison plots for AS and learned MM policies.

Default inputs:
    results/AS/as_for_rl_comparison.csv
    results/AS/thesis_plots/as_test_strategy_summary.csv
    runs/mm_risk_sweep_all_test_24327065/results/mm_risk_sweep_all_test/
        mm_risk_sweep_all_test_episode_metrics.csv
    results/MM_risk_sweep/thesis_plots/mm_risk_sweep_summary.csv
    results/MM_risk_sweep/thesis_plots/action_distribution_summary.csv

Outputs:
    results/AS_vs_MM_comparison/thesis_plots/
        01_as_vs_rl_activity_frontier.png/pdf
        02_normalized_inventory_response.png/pdf
        03_activity_mechanism_decomposition.png/pdf
        04_learned_quote_skew_proxy.png/pdf
        05_distribution_comparison.png/pdf
        as_vs_mm_policy_summary.csv
        rl_quote_skew_proxy.csv
        plot_manifest.json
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


DEFAULT_AS_EPISODES = Path("results/AS/as_for_rl_comparison.csv")
DEFAULT_AS_SUMMARY = Path("results/AS/thesis_plots/as_test_strategy_summary.csv")
DEFAULT_MM_EPISODES = Path(
    "runs/mm_risk_sweep_all_test_24327065/results/mm_risk_sweep_all_test/"
    "mm_risk_sweep_all_test_episode_metrics.csv"
)
DEFAULT_MM_SUMMARY = Path("results/MM_risk_sweep/thesis_plots/mm_risk_sweep_summary.csv")
DEFAULT_MM_ACTIONS = Path("results/MM_risk_sweep/thesis_plots/action_distribution_summary.csv")
DEFAULT_OUT_DIR = Path("results/AS_vs_MM_comparison/thesis_plots")

RHO_MULTIPLIERS = {
    "rho0": 0.0,
    "rho0p1": 0.1,
    "rho0p25": 0.25,
    "rho0p5": 0.5,
    "rho0p75": 0.75,
    "rho1": 1.0,
    "rho2": 2.0,
    "rho4": 4.0,
}
RHO_ORDER = tuple(RHO_MULTIPLIERS.keys())
RHO_TICK_LABELS = {
    "rho0": "0",
    "rho0p1": "0.1",
    "rho0p25": "0.25",
    "rho0p5": "0.5",
    "rho0p75": "0.75",
    "rho1": "1",
    "rho2": "2",
    "rho4": "4",
}

AS_VARIANT_ORDER = ("risk0", "risk0p25", "risk0p5", "risk1")
AS_RISK_LABELS = {
    "risk0": "0",
    "risk0p25": "0.25",
    "risk0p5": "0.5",
    "risk1": "1",
}

SELECTED_DISTRIBUTION_POLICIES = (
    "AS risk 0",
    "AS risk 1",
    "RL 0",
    "RL 0.25",
    "RL 0.5",
    "RL 4",
    "No-trade",
)

COLORS = {
    "as": "#2563EB",
    "rl": "#D97706",
    "baseline": "#334155",
    "green": "#059669",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "cyan": "#0891B2",
    "gold": "#CA8A04",
    "grid": "#E2E8F0",
    "light_grid": "#F1F5F9",
    "text": "#0F172A",
    "muted": "#475569",
    "spine": "#334155",
    "zero": "#94A3B8",
    "white": "#FFFFFF",
}

FAMILY_COLORS = {
    "AS": COLORS["as"],
    "Learned MM": COLORS["rl"],
    "Baseline": COLORS["baseline"],
}
FAMILY_MARKERS = {
    "AS": "o",
    "Learned MM": "s",
    "Baseline": "D",
}

AS_SUMMARY_COLUMNS = (
    "strategy",
    "strategy_variant",
    "strategy_label",
    "risk_aversion",
    "mean_final_pv",
    "mean_avg_q2",
    "mean_fill_rate",
    "mean_order_submission_rate",
    "mean_no_trade_rate",
    "mean_max_drawdown",
)
MM_SUMMARY_COLUMNS = (
    "rho_label",
    "rho_position",
    "rho_multiplier",
    "mean_squared_inventory_mean",
    "final_portfolio_value_mean",
    "max_drawdown_portfolio_value_mean",
    "no_trade_rate_mm_mean",
    "order_submission_rate_mm_mean",
    "mean_market_share_mean",
)
MM_EPISODE_COLUMNS = (
    "restore_run",
    "combo",
    "env_index",
    "mm_mean_inventory",
    "mean_quote_skew",
    "mean_squared_inventory",
    "final_portfolio_value",
    "max_drawdown_portfolio_value",
    "no_trade_rate_mm",
    "order_submission_rate_mm",
    "mean_market_share",
)
AS_EPISODE_COLUMNS = (
    "strategy",
    "strategy_variant",
    "final_pv",
    "avg_q2",
    "max_drawdown",
    "no_trade_rate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate direct AS-vs-learned-MM thesis comparison plots.",
    )
    parser.add_argument("--as-episodes", type=Path, default=DEFAULT_AS_EPISODES)
    parser.add_argument("--as-summary", type=Path, default=DEFAULT_AS_SUMMARY)
    parser.add_argument("--mm-episodes", type=Path, default=DEFAULT_MM_EPISODES)
    parser.add_argument("--mm-summary", type=Path, default=DEFAULT_MM_SUMMARY)
    parser.add_argument("--mm-actions", type=Path, default=DEFAULT_MM_ACTIONS)
    parser.add_argument("--combo", default="LL")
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


def ci95(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) <= 1:
        return 0.0
    return float(1.96 * values.std(ddof=1) / math.sqrt(len(values)))


def drawdown_magnitude(value: float) -> float:
    if not np.isfinite(value):
        return float("nan")
    if value < 0:
        return float(-value)
    return float(value)


def rho_display_label(label: str) -> str:
    return RHO_TICK_LABELS.get(label, str(label).replace("rho", ""))


def as_display_label(row: pd.Series) -> str:
    strategy = str(row["strategy"])
    if strategy == "as_classical_control":
        variant = str(row["strategy_variant"])
        risk_label = AS_RISK_LABELS.get(variant)
        if risk_label is None:
            risk_label = f"{float(row['risk_aversion']):.8g}"
        return f"AS risk {risk_label}"
    if strategy == "symmetric_mm":
        return "Symmetric MM"
    if strategy == "no_trade":
        return "No-trade"
    return str(row.get("strategy_label", strategy)).replace("_", " ")


def policy_sort_key(row: pd.Series) -> tuple[int, float, str]:
    family_order = {"AS": 0, "Learned MM": 1, "Baseline": 2}
    risk = row.get("risk_multiplier")
    risk_value = float(risk) if pd.notna(risk) else 99.0
    return family_order.get(str(row["family"]), 9), risk_value, str(row["policy_label"])


def prepare_as_policy_summary(as_summary: pd.DataFrame) -> pd.DataFrame:
    validate_columns(as_summary, AS_SUMMARY_COLUMNS, source="AS summary")
    df = coerce_numeric(
        as_summary,
        skip=("strategy", "strategy_variant", "strategy_label", "risk_aversion_label"),
    )

    rows: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        row_s = pd.Series(row._asdict())
        strategy = str(row_s["strategy"])
        variant = str(row_s["strategy_variant"])
        label = as_display_label(row_s)
        is_as = strategy == "as_classical_control"
        is_no_trade = strategy == "no_trade"
        is_symmetric = strategy == "symmetric_mm"
        if not (is_as or is_no_trade or is_symmetric):
            continue

        risk_multiplier = float(row_s["risk_aversion"]) if is_as else np.nan
        order_submission = float(row_s["mean_order_submission_rate"])
        unfilled_rate = float(row_s["mean_no_trade_rate"]) if not is_no_trade else 0.0
        explicit_no_trade = 1.0 if is_no_trade else 0.0
        realized_proxy = 0.0 if is_no_trade else float(max(0.0, 1.0 - unfilled_rate))
        family = "AS" if is_as else "Baseline"

        rows.append(
            {
                "policy_id": f"as_{variant}" if is_as else f"baseline_{strategy}",
                "policy_label": label,
                "family": family,
                "source_family": "AS classical" if is_as else "Baseline",
                "risk_label": str(row_s.get("risk_aversion_label", variant)),
                "risk_multiplier": risk_multiplier,
                "mean_q2": float(row_s["mean_avg_q2"]),
                "mean_final_pv": float(row_s["mean_final_pv"]),
                "mean_drawdown_magnitude": drawdown_magnitude(float(row_s["mean_max_drawdown"])),
                "order_submission_rate": order_submission,
                "fill_or_market_share_proxy": realized_proxy,
                "fill_rate": float(row_s["mean_fill_rate"]),
                "market_share": np.nan,
                "explicit_no_trade_rate": explicit_no_trade,
                "as_unfilled_rate": unfilled_rate,
                "activity_size_rate": order_submission,
                "episodes": int(row_s["episodes"]) if "episodes" in row_s and pd.notna(row_s["episodes"]) else np.nan,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("AS summary did not contain AS, symmetric_mm, or no_trade rows.")
    return out


def prepare_mm_policy_summary(mm_summary: pd.DataFrame) -> pd.DataFrame:
    validate_columns(mm_summary, MM_SUMMARY_COLUMNS, source="MM summary")
    df = coerce_numeric(mm_summary, skip=("rho_label",))
    df = df[df["rho_label"].astype(str).isin(RHO_MULTIPLIERS)].copy()
    if df.empty:
        raise ValueError("MM summary did not contain known rho labels.")

    rows: list[dict[str, object]] = []
    for row in df.sort_values("rho_position").itertuples(index=False):
        row_s = pd.Series(row._asdict())
        rho_label = str(row_s["rho_label"])
        rho_multiplier = float(row_s["rho_multiplier"])
        order_submission = float(row_s["order_submission_rate_mm_mean"])
        market_share = float(row_s["mean_market_share_mean"])
        explicit_no_trade = float(row_s["no_trade_rate_mm_mean"])
        rows.append(
            {
                "policy_id": f"rl_{rho_label}",
                "policy_label": f"RL {rho_display_label(rho_label)}",
                "family": "Learned MM",
                "source_family": "Learned MM",
                "risk_label": rho_label,
                "risk_multiplier": rho_multiplier,
                "mean_q2": float(row_s["mean_squared_inventory_mean"]),
                "mean_final_pv": float(row_s["final_portfolio_value_mean"]),
                "mean_drawdown_magnitude": float(row_s["max_drawdown_portfolio_value_mean"]),
                "order_submission_rate": order_submission,
                "fill_or_market_share_proxy": market_share,
                "fill_rate": np.nan,
                "market_share": market_share,
                "explicit_no_trade_rate": explicit_no_trade,
                "as_unfilled_rate": np.nan,
                "activity_size_rate": order_submission,
                "episodes": int(row_s["episodes"]) if "episodes" in row_s and pd.notna(row_s["episodes"]) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_policy_summary(as_summary: pd.DataFrame, mm_summary: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat(
        [prepare_as_policy_summary(as_summary), prepare_mm_policy_summary(mm_summary)],
        ignore_index=True,
    )
    combined["_sort"] = combined.apply(policy_sort_key, axis=1)
    combined = combined.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
    return combined


def prepare_mm_episode_metrics(mm_episodes: pd.DataFrame, *, combo: str) -> pd.DataFrame:
    validate_columns(mm_episodes, MM_EPISODE_COLUMNS, source="MM episodes")
    df = coerce_numeric(
        mm_episodes,
        skip=("restore_project", "restore_run", "combo", "inv_penalty", "source_summary_json", "source_episode_csv"),
    )
    df["rho_label"] = df["restore_run"].astype(str)
    df = df[(df["combo"].astype(str) == combo) & df["rho_label"].isin(RHO_MULTIPLIERS)].copy()
    if df.empty:
        raise ValueError(f"No MM episode rows found for combo={combo!r}.")
    df["rho_multiplier"] = df["rho_label"].map(RHO_MULTIPLIERS).astype(float)
    df["rho_position"] = df["rho_label"].map({label: idx for idx, label in enumerate(RHO_ORDER)})
    df = df.sort_values(["rho_position", "env_index"]).reset_index(drop=True)
    return df


def build_rl_quote_skew_proxy(mm_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for rho_label, part in mm_metrics.groupby("rho_label", sort=False):
        x = pd.to_numeric(part["mm_mean_inventory"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(part["mean_quote_skew"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        if len(x) > 1 and float(np.var(x)) > 0:
            x_centered = x - float(np.mean(x))
            y_centered = y - float(np.mean(y))
            beta = float(np.sum(x_centered * y_centered) / np.sum(x_centered**2))
            intercept = float(np.mean(y) - beta * np.mean(x))
            corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else float("nan")
        else:
            beta = float("nan")
            intercept = float("nan")
            corr = float("nan")

        rows.append(
            {
                "rho_label": rho_label,
                "rho_multiplier": RHO_MULTIPLIERS.get(str(rho_label), np.nan),
                "rho_position": RHO_ORDER.index(str(rho_label)) if str(rho_label) in RHO_ORDER else np.nan,
                "policy_label": f"RL {rho_display_label(str(rho_label))}",
                "beta_quote_skew_on_inventory": beta,
                "intercept": intercept,
                "corr_quote_skew_inventory": corr,
                "episodes": int(len(x)),
                "mean_inventory": float(np.mean(x)) if len(x) else float("nan"),
                "mean_quote_skew": float(np.mean(y)) if len(y) else float("nan"),
                "mean_q2": float(pd.to_numeric(part["mean_squared_inventory"], errors="coerce").mean()),
                "no_trade_rate": float(pd.to_numeric(part["no_trade_rate_mm"], errors="coerce").mean()),
                "order_submission_rate": float(pd.to_numeric(part["order_submission_rate_mm"], errors="coerce").mean()),
                "market_share": float(pd.to_numeric(part["mean_market_share"], errors="coerce").mean()),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values("rho_position").reset_index(drop=True)


def build_normalized_inventory_response(policy_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for family in ("AS", "Learned MM"):
        part = policy_summary[policy_summary["family"].eq(family)].copy()
        if part.empty:
            continue
        baseline = part[np.isclose(part["risk_multiplier"].astype(float), 0.0, equal_nan=False)]
        if baseline.empty:
            raise ValueError(f"Missing risk-neutral baseline for {family}.")
        baseline_q2 = float(baseline.iloc[0]["mean_q2"])
        if baseline_q2 <= 0 or not np.isfinite(baseline_q2):
            raise ValueError(f"Invalid {family} risk-neutral mean_q2={baseline_q2!r}.")
        part["relative_mean_q2"] = part["mean_q2"].astype(float) / baseline_q2
        if family == "AS":
            part["activity_overlay_rate"] = part["as_unfilled_rate"].astype(float)
            part["activity_overlay_label"] = "AS unfilled/no-fill rate"
        else:
            part["activity_overlay_rate"] = part["explicit_no_trade_rate"].astype(float)
            part["activity_overlay_label"] = "RL explicit no-trade rate"
        rows.append(part)
    if not rows:
        raise ValueError("No AS or learned MM rows available for normalized response.")
    return pd.concat(rows, ignore_index=True)


def build_distribution_frame(
    as_episodes: pd.DataFrame,
    mm_metrics: pd.DataFrame,
    *,
    max_points_per_policy: int,
    random_seed: int,
) -> pd.DataFrame:
    validate_columns(as_episodes, AS_EPISODE_COLUMNS, source="AS episodes")
    as_df = coerce_numeric(
        as_episodes,
        skip=(
            "strategy",
            "strategy_variant",
            "strategy_label",
            "baseline_family",
            "split",
            "date",
            "episode_id",
            "gamma_label",
            "risk_aversion_label",
            "data_format",
            "fill_model",
            "horizon_mode",
        ),
    )

    rows: list[pd.DataFrame] = []
    as_selected = {
        ("as_classical_control", "risk0"): "AS risk 0",
        ("as_classical_control", "risk1"): "AS risk 1",
        ("no_trade", "no_trade"): "No-trade",
    }
    for (strategy, variant), label in as_selected.items():
        part = as_df[
            as_df["strategy"].astype(str).eq(strategy)
            & as_df["strategy_variant"].astype(str).eq(variant)
        ].copy()
        if part.empty:
            continue
        part = part.rename(
            columns={
                "final_pv": "final_pv",
                "avg_q2": "avg_q2",
                "max_drawdown": "raw_drawdown",
            }
        )
        part["policy_label"] = label
        part["family"] = "AS" if strategy == "as_classical_control" else "Baseline"
        part["drawdown_magnitude"] = -part["raw_drawdown"].astype(float).clip(upper=0.0)
        rows.append(part[["policy_label", "family", "final_pv", "avg_q2", "drawdown_magnitude"]])

    rl_selected = {
        "rho0": "RL 0",
        "rho0p25": "RL 0.25",
        "rho0p5": "RL 0.5",
        "rho4": "RL 4",
    }
    for rho_label, label in rl_selected.items():
        part = mm_metrics[mm_metrics["rho_label"].astype(str).eq(rho_label)].copy()
        if part.empty:
            continue
        part["policy_label"] = label
        part["family"] = "Learned MM"
        part["final_pv"] = part["final_portfolio_value"].astype(float)
        part["avg_q2"] = part["mean_squared_inventory"].astype(float)
        part["drawdown_magnitude"] = part["max_drawdown_portfolio_value"].astype(float)
        rows.append(part[["policy_label", "family", "final_pv", "avg_q2", "drawdown_magnitude"]])

    if not rows:
        raise ValueError("No rows available for distribution comparison.")
    out = pd.concat(rows, ignore_index=True)
    out["policy_label"] = pd.Categorical(
        out["policy_label"],
        categories=[label for label in SELECTED_DISTRIBUTION_POLICIES if label in set(out["policy_label"])],
        ordered=True,
    )
    out = out.dropna(subset=["policy_label"]).sort_values("policy_label").reset_index(drop=True)

    if max_points_per_policy > 0:
        sampled = []
        for label, part in out.groupby("policy_label", observed=True, sort=False):
            if len(part) > max_points_per_policy:
                sampled.append(part.sample(n=max_points_per_policy, random_state=random_seed))
            else:
                sampled.append(part)
        out = pd.concat(sampled, ignore_index=True)
    return out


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


def marker_size(rate: float) -> float:
    if not np.isfinite(rate):
        rate = 0.0
    return 46.0 + 190.0 * max(0.0, min(1.0, float(rate)))


def annotate_frontier_points(ax: plt.Axes, row: pd.Series) -> None:
    important = {
        "AS risk 0": (-18, 8),
        "AS risk 1": (-28, -16),
        "RL 0": (6, -10),
        "RL 0.25": (6, 7),
        "RL 0.5": (7, -14),
        "No-trade": (7, 8),
    }
    label = str(row["policy_label"])
    if label not in important:
        return
    ax.annotate(
        label,
        (float(row["mean_q2"]), float(row["mean_final_pv"])),
        xytext=important[label],
        textcoords="offset points",
        fontsize=8.4,
        color=COLORS["text"],
    )


def plot_activity_frontier(
    policy_summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    for family in ("AS", "Learned MM"):
        part = policy_summary[policy_summary["family"].eq(family)].sort_values("risk_multiplier")
        if len(part) > 1:
            ax.plot(
                part["mean_q2"],
                part["mean_final_pv"],
                color=FAMILY_COLORS[family],
                linewidth=1.5,
                alpha=0.45,
                zorder=1,
            )

    for family, part in policy_summary.groupby("family", sort=False):
        color = FAMILY_COLORS.get(str(family), COLORS["muted"])
        marker = FAMILY_MARKERS.get(str(family), "o")
        ax.scatter(
            part["mean_q2"],
            part["mean_final_pv"],
            s=[marker_size(v) for v in part["activity_size_rate"]],
            marker=marker,
            color=color,
            alpha=0.9,
            edgecolor=COLORS["white"],
            linewidth=0.9,
            label=str(family),
            zorder=3,
        )
        for _, row in part.iterrows():
            annotate_frontier_points(ax, row)

    ax.axhline(0.0, linestyle=":", linewidth=0.95, color=COLORS["zero"], alpha=0.9)
    ax.set_title("AS and learned-MM risk-return-activity frontier")
    ax.set_xlabel("Mean average squared inventory")
    ax.set_ylabel("Mean final portfolio value")
    ax.set_xlim(left=-8, right=max(policy_summary["mean_q2"].astype(float).max() * 1.08, 10))
    y = policy_summary["mean_final_pv"].astype(float)
    ax.set_ylim(bottom=float(y.min()) - 4.0, top=max(2.0, float(y.max()) + 2.0))
    setup_axis(ax, xgrid=True)

    legend = ax.legend(loc="lower left", handlelength=1.2)
    for handle in legend.legend_handles:
        handle.set_sizes([80])

    size_handles = [
        ax.scatter([], [], s=marker_size(1.0), color=COLORS["muted"], edgecolor="white", linewidth=0.8),
        ax.scatter([], [], s=marker_size(0.05), color=COLORS["muted"], edgecolor="white", linewidth=0.8),
    ]
    size_legend = ax.legend(
        size_handles,
        ["active quoting", "low activity"],
        loc="upper right",
        title="Marker size",
        handletextpad=1.2,
    )
    ax.add_artist(legend)
    ax.add_artist(size_legend)

    fig.tight_layout()
    return save_figure(fig, out_dir, "01_as_vs_rl_activity_frontier", formats, dpi)


def plot_normalized_inventory_response(
    normalized: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    panels = [("AS", "AS risk multiplier", "AS unfilled/no-fill rate"), ("Learned MM", "rho_MM / rho*_MM", "explicit no-trade rate")]

    for ax, (family, xlabel, overlay_label) in zip(axes, panels):
        part = normalized[normalized["family"].eq(family)].sort_values("risk_multiplier")
        color = FAMILY_COLORS[family]
        ax.plot(
            part["risk_multiplier"],
            part["relative_mean_q2"],
            marker=FAMILY_MARKERS[family],
            color=color,
            markerfacecolor="white",
            markeredgewidth=1.7,
            linewidth=2.0,
            label="relative Q2",
        )
        ax.plot(
            part["risk_multiplier"],
            part["activity_overlay_rate"],
            marker="o",
            linestyle="--",
            color=COLORS["green"] if family == "AS" else COLORS["red"],
            markerfacecolor="white",
            markeredgewidth=1.4,
            linewidth=1.5,
            label=overlay_label,
        )
        ax.axhline(1.0, linestyle=":", linewidth=0.9, color=COLORS["zero"])
        ax.set_title(f"{family}")
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.04, 1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        setup_axis(ax, xgrid=True)
        ax.legend(loc="best", handlelength=1.6)

    axes[0].set_ylabel("Relative rate")
    fig.suptitle("Inventory-risk response normalized within each policy family", y=1.02, fontsize=11.2, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir, "02_normalized_inventory_response", formats, dpi)


def plot_activity_mechanism_decomposition(
    policy_summary: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    selected = [
        "AS risk 0",
        "AS risk 1",
        "Symmetric MM",
        "RL 0",
        "RL 0.25",
        "RL 0.5",
        "RL 4",
        "No-trade",
    ]
    df = policy_summary[policy_summary["policy_label"].isin(selected)].copy()
    order = [label for label in selected if label in set(df["policy_label"])]
    df["policy_label"] = pd.Categorical(df["policy_label"], categories=order, ordered=True)
    df = df.sort_values("policy_label")

    explicit = df["explicit_no_trade_rate"].fillna(0.0).astype(float).to_numpy()
    realized = df["fill_or_market_share_proxy"].fillna(0.0).astype(float).to_numpy()
    submitted_unrealized = []
    for row, realized_value in zip(df.itertuples(index=False), realized):
        if row.family == "AS" or row.policy_label == "Symmetric MM":
            submitted_unrealized.append(float(row.as_unfilled_rate))
        elif row.policy_label == "No-trade":
            submitted_unrealized.append(0.0)
        else:
            submitted_unrealized.append(max(0.0, float(row.order_submission_rate) - float(realized_value)))
    submitted_unrealized_arr = np.asarray(submitted_unrealized, dtype=float)

    fig, ax = plt.subplots(figsize=(8.8, 4.95))
    x = np.arange(len(df))
    ax.bar(
        x,
        realized,
        color=COLORS["green"],
        edgecolor="white",
        linewidth=0.7,
        label="realised fill/share proxy",
    )
    ax.bar(
        x,
        submitted_unrealized_arr,
        bottom=realized,
        color=COLORS["as"],
        alpha=0.72,
        edgecolor="white",
        linewidth=0.7,
        label="submitted but not filled/shared",
    )
    ax.bar(
        x,
        explicit,
        bottom=realized + submitted_unrealized_arr,
        color=COLORS["red"],
        alpha=0.78,
        edgecolor="white",
        linewidth=0.7,
        label="explicit inactive/no-trade",
    )

    ax.set_title("Activity mechanism: quoting versus explicit inactivity", pad=8)
    ax.set_ylabel("Episode-step rate / share proxy")
    ax.set_xticks(x)
    ax.set_xticklabels([str(label) for label in df["policy_label"]], rotation=24, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    setup_axis(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=3, handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return save_figure(fig, out_dir, "03_activity_mechanism_decomposition", formats, dpi)


def plot_learned_quote_skew_proxy(
    quote_proxy: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.2, 4.45))
    x = quote_proxy["rho_position"].astype(float).to_numpy()
    beta = quote_proxy["beta_quote_skew_on_inventory"].astype(float).to_numpy()

    ax.plot(
        x,
        beta,
        marker="s",
        color=COLORS["rl"],
        markerfacecolor="white",
        markeredgewidth=1.7,
        linewidth=2.0,
        label="quote-skew beta",
    )
    ax.axhline(0.0, linestyle=":", linewidth=1.0, color=COLORS["zero"])
    ax.set_title("Learned-MM quote-skew inventory proxy")
    ax.set_xlabel("rho_MM multiplier")
    ax.set_ylabel("Slope: mean quote skew on mean inventory")
    ax.set_xticks(x)
    ax.set_xticklabels([rho_display_label(label) for label in quote_proxy["rho_label"]])
    setup_axis(ax, xgrid=True)

    ax2 = ax.twinx()
    ax2.plot(
        x,
        quote_proxy["no_trade_rate"].astype(float),
        marker="o",
        linestyle="--",
        color=COLORS["red"],
        markerfacecolor="white",
        markeredgewidth=1.4,
        linewidth=1.5,
        label="explicit no-trade",
    )
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_ylabel("Explicit no-trade rate")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.tick_params(axis="y", colors=COLORS["text"])
    ax2.spines["right"].set_color(COLORS["spine"])
    ax2.spines["right"].set_linewidth(0.85)

    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="best", handlelength=1.7)

    ax.annotate(
        "negative slope is AS-like",
        xy=(x[0], beta[0]),
        xytext=(0.15, 0.1),
        textcoords="axes fraction",
        fontsize=8.5,
        color=COLORS["muted"],
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "04_learned_quote_skew_proxy", formats, dpi)


def plot_distribution_comparison(
    distribution: pd.DataFrame,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    metrics = [
        ("final_pv", "Final portfolio value"),
        ("avg_q2", "Average squared inventory"),
        ("drawdown_magnitude", "Drawdown magnitude"),
    ]
    labels = [str(label) for label in distribution["policy_label"].cat.categories]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.3))

    for ax, (col, title) in zip(axes, metrics):
        data = [
            distribution.loc[distribution["policy_label"].astype(str).eq(label), col].astype(float).to_numpy()
            for label in labels
        ]
        box = ax.boxplot(
            data,
            tick_labels=labels,
            showmeans=True,
            showfliers=False,
            whis=(5, 95),
            patch_artist=True,
            medianprops={"color": COLORS["text"], "linewidth": 1.1},
            meanprops={
                "marker": "D",
                "markerfacecolor": COLORS["gold"],
                "markeredgecolor": "white",
                "markersize": 4.0,
            },
        )
        for patch, label in zip(box["boxes"], labels):
            family = str(distribution.loc[distribution["policy_label"].astype(str).eq(label), "family"].iloc[0])
            patch.set_facecolor(FAMILY_COLORS.get(family, COLORS["muted"]))
            patch.set_alpha(0.23)
            patch.set_edgecolor(FAMILY_COLORS.get(family, COLORS["muted"]))
            patch.set_linewidth(1.0)
        for item in box["whiskers"] + box["caps"]:
            item.set_color(COLORS["muted"])
            item.set_linewidth(0.85)
        if col == "final_pv":
            ax.axhline(0.0, linestyle=":", linewidth=0.9, color=COLORS["zero"])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        setup_axis(ax)

    fig.suptitle("Distributional comparison of selected policies", y=1.02, fontsize=11.2, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir, "05_distribution_comparison", formats, dpi)


def write_manifest(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    generated_files: Sequence[str],
    policy_summary_csv: Path,
    quote_proxy_csv: Path,
    policy_summary: pd.DataFrame,
    quote_proxy: pd.DataFrame,
) -> Path:
    manifest = {
        "schema_version": 1,
        "purpose": "as_vs_learned_mm_comparison_plots",
        "combo": args.combo,
        "inputs": {
            "as_episodes": str(args.as_episodes),
            "as_summary": str(args.as_summary),
            "mm_episodes": str(args.mm_episodes),
            "mm_summary": str(args.mm_summary),
            "mm_actions": str(args.mm_actions),
        },
        "outputs": list(generated_files),
        "tables": {
            "policy_summary": str(policy_summary_csv),
            "rl_quote_skew_proxy": str(quote_proxy_csv),
        },
        "policy_count": int(len(policy_summary)),
        "quote_proxy_rows": int(len(quote_proxy)),
        "notes": [
            "AS no_trade_rate is interpreted as a realised no-fill/unfilled-step rate for active quoting strategies.",
            "Learned MM no_trade_rate_mm is interpreted as explicit inactive/no-trade action rate.",
            "The quote-skew figure is an episode-level proxy: mean_quote_skew regressed on episode mean inventory.",
            "True inventory-conditioned heatmaps require per-step action and inventory traces not present in the current CSV artifacts.",
        ],
    }
    path = out_dir / "plot_manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return path


def run(args: argparse.Namespace) -> dict[str, object]:
    configure_style()

    as_episodes = read_csv_required(args.as_episodes)
    as_summary = read_csv_required(args.as_summary)
    mm_episodes_raw = read_csv_required(args.mm_episodes)
    mm_summary = read_csv_required(args.mm_summary)

    # The action summary is not needed for the five figures, but validating it here
    # keeps the output manifest tied to the same thesis MM plot artifact set.
    read_csv_required(args.mm_actions)

    mm_metrics = prepare_mm_episode_metrics(mm_episodes_raw, combo=args.combo)
    policy_summary = build_policy_summary(as_summary, mm_summary)
    normalized = build_normalized_inventory_response(policy_summary)
    quote_proxy = build_rl_quote_skew_proxy(mm_metrics)
    distribution = build_distribution_frame(
        as_episodes,
        mm_metrics,
        max_points_per_policy=int(args.max_boxplot_points),
        random_seed=int(args.random_seed),
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_summary_csv = out_dir / "as_vs_mm_policy_summary.csv"
    quote_proxy_csv = out_dir / "rl_quote_skew_proxy.csv"
    policy_summary.to_csv(policy_summary_csv, index=False)
    quote_proxy.to_csv(quote_proxy_csv, index=False)

    generated_files: list[str] = []
    generated_files.extend(plot_activity_frontier(policy_summary, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_normalized_inventory_response(normalized, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_activity_mechanism_decomposition(policy_summary, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_learned_quote_skew_proxy(quote_proxy, out_dir, args.formats, args.dpi))
    generated_files.extend(plot_distribution_comparison(distribution, out_dir, args.formats, args.dpi))

    manifest_path = write_manifest(
        out_dir,
        args=args,
        generated_files=generated_files,
        policy_summary_csv=policy_summary_csv,
        quote_proxy_csv=quote_proxy_csv,
        policy_summary=policy_summary,
        quote_proxy=quote_proxy,
    )

    return {
        "policy_summary": policy_summary,
        "normalized": normalized,
        "quote_proxy": quote_proxy,
        "distribution": distribution,
        "generated_files": generated_files,
        "policy_summary_csv": policy_summary_csv,
        "quote_proxy_csv": quote_proxy_csv,
        "manifest": manifest_path,
    }


def main() -> None:
    args = parse_args()
    result = run(args)
    print(f"Wrote {len(result['generated_files'])} figure files to {args.out_dir}")
    print(f"Wrote summary CSV: {result['policy_summary_csv']}")
    print(f"Wrote quote-skew proxy CSV: {result['quote_proxy_csv']}")
    print(f"Wrote manifest: {result['manifest']}")


if __name__ == "__main__":
    main()
