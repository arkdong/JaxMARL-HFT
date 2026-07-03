import unittest

import numpy as np

from gymnax_exchange.jaxrl.MARL.exec_risk_eval_metrics import execution_action_rates


EX_BATCH_IMPORT_ERROR = None
try:
    from gymnax_exchange.jaxrl.MARL.eval_ex_risk_sweep_all_checkpoints import (
        EXECUTION_RISK_EPISODE_FIELDS,
        RHO_ORDER,
        _fieldnames,
        _parse_run_list,
    )
except ModuleNotFoundError as exc:
    EX_BATCH_IMPORT_ERROR = exc
    EXECUTION_RISK_EPISODE_FIELDS = []
    RHO_ORDER = []
    _fieldnames = None
    _parse_run_list = None


class ExecutionActionBucketTest(unittest.TestCase):
    def test_fixed_quants_complex_action_rates(self):
        actions = np.arange(13)
        rates = execution_action_rates(actions)

        self.assertAlmostEqual(rates["no_trade_rate_ex"], 1 / 13)
        self.assertAlmostEqual(rates["far_touch_rate"], 3 / 13)
        self.assertAlmostEqual(rates["mid_rate"], 3 / 13)
        self.assertAlmostEqual(rates["near_touch_rate"], 3 / 13)
        self.assertAlmostEqual(rates["passive_price_rate"], 3 / 13)
        self.assertAlmostEqual(rates["medium_order_rate_2x"], 4 / 13)
        self.assertAlmostEqual(rates["large_order_rate_5x"], 4 / 13)


@unittest.skipIf(
    EX_BATCH_IMPORT_ERROR is not None,
    "exec risk batch eval dependencies are not installed",
)
class ExecutionRiskBatchEvalTest(unittest.TestCase):
    def test_parse_run_list_defaults_to_ordered_rho_grid(self):
        self.assertEqual(_parse_run_list(""), list(RHO_ORDER))
        self.assertEqual(_parse_run_list(["rho0p25", "rho1"]), ["rho0p25", "rho1"])

    def test_parse_run_list_rejects_unknown_labels(self):
        with self.assertRaisesRegex(ValueError, "Unknown BATCH_RUNS"):
            _parse_run_list("rho0,rho99")

    def test_aggregate_field_order_contains_execution_metrics(self):
        row = {
            "restore_project": "Thesis-exec-risk",
            "restore_run": "rho1",
            "checkpoint_step": "123",
            "combo": "LL",
            "env_index": "0",
        }
        row.update({name: "0.0" for name in EXECUTION_RISK_EPISODE_FIELDS})

        names = _fieldnames([row])

        self.assertEqual(len(names), len(set(names)))
        for name in EXECUTION_RISK_EPISODE_FIELDS:
            self.assertIn(name, names)
        self.assertLess(names.index("rho_ex"), names.index("sum_reward_base_ex"))
        self.assertLess(names.index("sum_reward_ex"), names.index("completion_rate"))


if __name__ == "__main__":
    unittest.main()
