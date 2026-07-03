import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "generate_exec_risk_sweep_thesis_plots.py"
)
SPEC = importlib.util.spec_from_file_location("exec_risk_thesis_plots", SCRIPT_PATH)
plots = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(plots)


def _episode_rows(labels=None, episodes_per_label=2):
    labels = list(labels or plots.RHO_ORDER)
    rows = []
    for rho_position, label in enumerate(labels):
        for env_index in range(episodes_per_label):
            rows.append(
                {
                    "restore_run": label,
                    "rho_ex": float(rho_position) * 0.1,
                    "checkpoint_step": 123,
                    "combo": "LL",
                    "env_index": env_index,
                    "sum_reward_base_ex": 10.0 + rho_position,
                    "sum_risk_penalty_ex": -float(rho_position),
                    "sum_reward_ex": 10.0,
                    "sum_slippage": -800.0 - rho_position,
                    "mean_slippage": -12.5,
                    "std_slippage": 1.0,
                    "sum_squared_remaining_qty": 1000.0 - rho_position,
                    "mean_squared_remaining_qty": 100.0 - rho_position,
                    "final_quant_left_before_terminal": float(6 - min(rho_position, 6)),
                    "terminal_doom_quant": float(6 - min(rho_position, 6)),
                    "completion_step": 40 + rho_position,
                    "completion_rate": 0.9 + rho_position * 0.01,
                    "no_trade_rate_ex": 0.10,
                    "far_touch_rate": 0.20,
                    "mid_rate": 0.20,
                    "near_touch_rate": 0.25,
                    "passive_price_rate": 0.25,
                    "large_order_rate_5x": 0.20,
                    "medium_order_rate_2x": 0.30,
                }
            )
    return rows


class ExecRiskThesisPlotDataTest(unittest.TestCase):
    def test_summary_schema_has_requested_execution_columns_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.csv"
            pd.DataFrame(_episode_rows()).to_csv(path, index=False)

            metrics = plots.prepare_episode_metrics(path, combo="LL", expected_episodes=2)
            summary = plots.build_summary(metrics)

        self.assertEqual(len(summary.columns), len(set(summary.columns)))
        for column in (
            "rho_label",
            "rho_ex",
            "mean_squared_remaining_qty_mean",
            "mean_squared_remaining_qty_ci95",
            "sum_slippage_mean",
            "sum_slippage_ci95",
            "final_quant_left_before_terminal_mean",
            "terminal_doom_quant_mean",
            "completion_step_mean",
            "completion_rate_mean",
        ):
            self.assertIn(column, summary.columns)

    def test_action_multiplier_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.csv"
            pd.DataFrame(_episode_rows()).to_csv(path, index=False)

            metrics = plots.prepare_episode_metrics(path, combo="LL", expected_episodes=2)
            actions = plots.action_distribution_summary(metrics)

        self.assertEqual(len(actions), len(plots.RHO_ORDER))
        self.assertAlmostEqual(actions.loc[0, "multiplier_no_trade"], 0.10)
        self.assertAlmostEqual(actions.loc[0, "multiplier_2x"], 0.30)
        self.assertAlmostEqual(actions.loc[0, "multiplier_5x"], 0.20)
        self.assertAlmostEqual(actions.loc[0, "multiplier_1x"], 0.40)
        self.assertAlmostEqual(actions.loc[0, "multiplier_bucket_sum"], 1.0)
        self.assertAlmostEqual(actions.loc[0, "price_bucket_sum"], 1.0)

    def test_unknown_rho_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.csv"
            pd.DataFrame(_episode_rows(labels=[*plots.RHO_ORDER, "rho99"])).to_csv(
                path, index=False
            )

            with self.assertRaisesRegex(ValueError, "Unknown rho labels"):
                plots.prepare_episode_metrics(path, combo="LL", expected_episodes=2)

    def test_trajectory_validation_preserves_order_and_shape(self):
        rows = []
        for label in plots.RHO_ORDER:
            for step in range(64):
                rows.append(
                    {
                        "rho_label": label,
                        "rho_ex": plots.RHO_MULTIPLIERS[label],
                        "step": step,
                        "mean_quant_left_before_terminal": 600.0 - step,
                        "q25": 590.0 - step,
                        "q75": 610.0 - step,
                        "ci95_low": 595.0 - step,
                        "ci95_high": 605.0 - step,
                    }
                )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory.csv"
            pd.DataFrame(rows).to_csv(path, index=False)

            trajectory = plots.load_trajectory(path, expected_steps=64, require=True)

        self.assertEqual(len(trajectory), len(plots.RHO_ORDER) * 64)
        self.assertEqual(trajectory.iloc[0]["rho_label"], "rho0")
        self.assertEqual(int(trajectory.iloc[0]["step"]), 0)
        self.assertEqual(trajectory.iloc[-1]["rho_label"], "rho4")
        self.assertEqual(int(trajectory.iloc[-1]["step"]), 63)


if __name__ == "__main__":
    unittest.main()
