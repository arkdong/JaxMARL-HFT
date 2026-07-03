import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "generate_as_vs_mm_comparison_plots.py"
)
SPEC = importlib.util.spec_from_file_location("as_vs_mm_comparison_plots", SCRIPT_PATH)
plots = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(plots)


def _as_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "strategy": "as_classical_control",
                "strategy_variant": "risk0",
                "strategy_label": "AS risk 0",
                "risk_aversion": 0.0,
                "risk_aversion_label": "risk0",
                "episodes": 4,
                "mean_final_pv": -1.0,
                "mean_avg_q2": 100.0,
                "mean_fill_rate": 0.01,
                "mean_order_submission_rate": 1.0,
                "mean_no_trade_rate": 0.80,
                "mean_max_drawdown": -2.0,
            },
            {
                "strategy": "as_classical_control",
                "strategy_variant": "risk1",
                "strategy_label": "AS risk 1",
                "risk_aversion": 1.0,
                "risk_aversion_label": "risk1",
                "episodes": 4,
                "mean_final_pv": -0.5,
                "mean_avg_q2": 80.0,
                "mean_fill_rate": 0.02,
                "mean_order_submission_rate": 1.0,
                "mean_no_trade_rate": 0.70,
                "mean_max_drawdown": -1.0,
            },
            {
                "strategy": "symmetric_mm",
                "strategy_variant": "symmetric_mm",
                "strategy_label": "Symmetric MM",
                "risk_aversion": 1.0,
                "risk_aversion_label": "risk1",
                "episodes": 4,
                "mean_final_pv": -1.0,
                "mean_avg_q2": 100.0,
                "mean_fill_rate": 0.01,
                "mean_order_submission_rate": 1.0,
                "mean_no_trade_rate": 0.80,
                "mean_max_drawdown": -2.0,
            },
            {
                "strategy": "no_trade",
                "strategy_variant": "no_trade",
                "strategy_label": "No-trade",
                "risk_aversion": 1.0,
                "risk_aversion_label": "risk1",
                "episodes": 4,
                "mean_final_pv": 0.0,
                "mean_avg_q2": 0.0,
                "mean_fill_rate": 0.0,
                "mean_order_submission_rate": 0.0,
                "mean_no_trade_rate": 1.0,
                "mean_max_drawdown": 0.0,
            },
        ]
    )


def _mm_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "rho_label": "rho0",
                "rho_position": 0,
                "rho_multiplier": 0.0,
                "episodes": 3,
                "mean_squared_inventory_mean": 200.0,
                "final_portfolio_value_mean": -20.0,
                "max_drawdown_portfolio_value_mean": 30.0,
                "no_trade_rate_mm_mean": 0.10,
                "order_submission_rate_mm_mean": 0.90,
                "mean_market_share_mean": 0.08,
            },
            {
                "rho_label": "rho0p25",
                "rho_position": 2,
                "rho_multiplier": 0.25,
                "episodes": 3,
                "mean_squared_inventory_mean": 100.0,
                "final_portfolio_value_mean": -10.0,
                "max_drawdown_portfolio_value_mean": 20.0,
                "no_trade_rate_mm_mean": 0.20,
                "order_submission_rate_mm_mean": 0.80,
                "mean_market_share_mean": 0.05,
            },
            {
                "rho_label": "rho0p5",
                "rho_position": 3,
                "rho_multiplier": 0.5,
                "episodes": 3,
                "mean_squared_inventory_mean": 2.0,
                "final_portfolio_value_mean": -2.0,
                "max_drawdown_portfolio_value_mean": 3.0,
                "no_trade_rate_mm_mean": 0.90,
                "order_submission_rate_mm_mean": 0.10,
                "mean_market_share_mean": 0.01,
            },
            {
                "rho_label": "rho4",
                "rho_position": 7,
                "rho_multiplier": 4.0,
                "episodes": 3,
                "mean_squared_inventory_mean": 1.0,
                "final_portfolio_value_mean": -1.0,
                "max_drawdown_portfolio_value_mean": 2.0,
                "no_trade_rate_mm_mean": 0.95,
                "order_submission_rate_mm_mean": 0.05,
                "mean_market_share_mean": 0.00,
            },
        ]
    )


def _mm_episodes() -> pd.DataFrame:
    rows = []
    values = {
        "rho0": [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0)],
        "rho0p25": [(0.0, 2.0), (1.0, 5.0), (2.0, 8.0)],
        "rho0p5": [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)],
        "rho4": [(0.0, 0.0), (1.0, 1.0), (2.0, 1.0)],
    }
    for rho_label, pairs in values.items():
        for env_index, (inventory, skew) in enumerate(pairs):
            rows.append(
                {
                    "restore_run": rho_label,
                    "combo": "LL",
                    "env_index": env_index,
                    "mm_mean_inventory": inventory,
                    "mean_quote_skew": skew,
                    "mean_squared_inventory": 10.0 + env_index,
                    "final_portfolio_value": -float(env_index),
                    "max_drawdown_portfolio_value": float(env_index),
                    "no_trade_rate_mm": 0.1,
                    "order_submission_rate_mm": 0.9,
                    "mean_market_share": 0.05,
                }
            )
    return pd.DataFrame(rows)


def _as_episodes() -> pd.DataFrame:
    rows = []
    for strategy, variant in [
        ("as_classical_control", "risk0"),
        ("as_classical_control", "risk1"),
        ("no_trade", "no_trade"),
    ]:
        for idx in range(4):
            rows.append(
                {
                    "strategy": strategy,
                    "strategy_variant": variant,
                    "final_pv": 0.0 if strategy == "no_trade" else -float(idx),
                    "avg_q2": 0.0 if strategy == "no_trade" else 10.0 + idx,
                    "max_drawdown": 0.0 if strategy == "no_trade" else -float(idx),
                    "no_trade_rate": 1.0 if strategy == "no_trade" else 0.8,
                }
            )
    return pd.DataFrame(rows)


class ASVsMMComparisonPlotsTest(unittest.TestCase):
    def test_unified_schema_contains_expected_families(self):
        summary = plots.build_policy_summary(_as_summary(), _mm_summary())

        self.assertIn("AS risk 0", set(summary["policy_label"]))
        self.assertIn("RL 0.25", set(summary["policy_label"]))
        self.assertIn("Symmetric MM", set(summary["policy_label"]))
        self.assertIn("No-trade", set(summary["policy_label"]))
        for column in (
            "mean_q2",
            "mean_final_pv",
            "mean_drawdown_magnitude",
            "order_submission_rate",
            "fill_or_market_share_proxy",
            "explicit_no_trade_rate",
            "as_unfilled_rate",
        ):
            self.assertIn(column, summary.columns)

    def test_as_no_trade_rate_is_unfilled_not_explicit_inactive(self):
        summary = plots.build_policy_summary(_as_summary(), _mm_summary())
        as_risk0 = summary[summary["policy_label"].eq("AS risk 0")].iloc[0]
        no_trade = summary[summary["policy_label"].eq("No-trade")].iloc[0]

        self.assertAlmostEqual(as_risk0["explicit_no_trade_rate"], 0.0)
        self.assertAlmostEqual(as_risk0["as_unfilled_rate"], 0.80)
        self.assertAlmostEqual(as_risk0["fill_or_market_share_proxy"], 0.20)
        self.assertAlmostEqual(no_trade["explicit_no_trade_rate"], 1.0)

    def test_normalized_inventory_uses_family_risk_neutral_baselines(self):
        summary = plots.build_policy_summary(_as_summary(), _mm_summary())
        normalized = plots.build_normalized_inventory_response(summary)

        as_risk1 = normalized[normalized["policy_label"].eq("AS risk 1")].iloc[0]
        rl_rho025 = normalized[normalized["policy_label"].eq("RL 0.25")].iloc[0]
        self.assertAlmostEqual(as_risk1["relative_mean_q2"], 0.80)
        self.assertAlmostEqual(rl_rho025["relative_mean_q2"], 0.50)

    def test_quote_skew_regression_proxy(self):
        metrics = plots.prepare_mm_episode_metrics(_mm_episodes(), combo="LL")
        proxy = plots.build_rl_quote_skew_proxy(metrics)

        rho0 = proxy[proxy["rho_label"].eq("rho0")].iloc[0]
        rho025 = proxy[proxy["rho_label"].eq("rho0p25")].iloc[0]
        self.assertAlmostEqual(rho0["beta_quote_skew_on_inventory"], 2.0)
        self.assertAlmostEqual(rho0["corr_quote_skew_inventory"], 1.0)
        self.assertAlmostEqual(rho025["beta_quote_skew_on_inventory"], 3.0)

    def test_smoke_generates_png_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            as_summary_path = root / "as_summary.csv"
            mm_summary_path = root / "mm_summary.csv"
            as_episodes_path = root / "as_episodes.csv"
            mm_episodes_path = root / "mm_episodes.csv"
            mm_actions_path = root / "mm_actions.csv"
            out_dir = root / "plots"

            _as_summary().to_csv(as_summary_path, index=False)
            _mm_summary().to_csv(mm_summary_path, index=False)
            _as_episodes().to_csv(as_episodes_path, index=False)
            _mm_episodes().to_csv(mm_episodes_path, index=False)
            pd.DataFrame({"rho_label": ["rho0"], "action_0": [100.0]}).to_csv(mm_actions_path, index=False)

            result = plots.run(
                argparse.Namespace(
                    as_episodes=as_episodes_path,
                    as_summary=as_summary_path,
                    mm_episodes=mm_episodes_path,
                    mm_summary=mm_summary_path,
                    mm_actions=mm_actions_path,
                    combo="LL",
                    out_dir=out_dir,
                    formats=["png"],
                    dpi=80,
                    max_boxplot_points=10,
                    random_seed=7,
                )
            )

            self.assertEqual(len(result["generated_files"]), 5)
            for path in result["generated_files"]:
                self.assertTrue(Path(path).exists(), path)
            self.assertTrue((out_dir / "as_vs_mm_policy_summary.csv").exists())
            self.assertTrue((out_dir / "rl_quote_skew_proxy.csv").exists())
            self.assertTrue((out_dir / "plot_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
