from __future__ import annotations

from typing import Any, Dict

import numpy as np


EXECUTION_RISK_EPISODE_FIELDS = [
    "rho_ex",
    "sum_reward_base_ex",
    "sum_risk_penalty_ex",
    "sum_reward_ex",
    "sum_slippage",
    "mean_slippage",
    "std_slippage",
    "sum_squared_remaining_qty",
    "mean_squared_remaining_qty",
    "final_quant_left_before_terminal",
    "terminal_doom_quant",
    "completion_step",
    "completion_rate",
    "no_trade_rate_ex",
    "far_touch_rate",
    "mid_rate",
    "near_touch_rate",
    "passive_price_rate",
    "large_order_rate_5x",
    "medium_order_rate_2x",
]

EXECUTION_FIXED_QUANTS_COMPLEX_ACTION_BUCKETS = {
    "no_trade_rate_ex": {0},
    "far_touch_rate": {1, 5, 9},
    "mid_rate": {2, 6, 10},
    "near_touch_rate": {3, 7, 11},
    "passive_price_rate": {4, 8, 12},
    "large_order_rate_5x": {9, 10, 11, 12},
    "medium_order_rate_2x": {5, 6, 7, 8},
}


def execution_action_rates(action_values: Any) -> Dict[str, float]:
    actions = np.asarray(action_values).reshape(-1)
    if actions.size == 0:
        return {
            name: float("nan")
            for name in EXECUTION_FIXED_QUANTS_COMPLEX_ACTION_BUCKETS
        }
    return {
        name: float(np.mean(np.isin(actions, list(bucket))))
        for name, bucket in EXECUTION_FIXED_QUANTS_COMPLEX_ACTION_BUCKETS.items()
    }


def completion_step_from_remaining(
    remaining_qty: np.ndarray | None,
    env_idx: int,
) -> int | str:
    if remaining_qty is None or env_idx >= remaining_qty.shape[1]:
        return ""
    values = np.asarray(remaining_qty[:, env_idx], dtype=float)
    completed = np.isfinite(values) & (values <= 0.0)
    if not np.any(completed):
        return ""
    return int(np.argmax(completed) + 1)


def completion_rate_from_remaining(
    remaining_qty: np.ndarray | None,
    env_idx: int,
) -> float | str:
    completion_step = completion_step_from_remaining(remaining_qty, env_idx)
    if completion_step == "":
        return "" if remaining_qty is None else 0.0
    return 1.0
