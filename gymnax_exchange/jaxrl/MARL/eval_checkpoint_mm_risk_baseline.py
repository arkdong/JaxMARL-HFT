"""
Frozen validation baseline evaluation for a 2-player MM-risk checkpoint.

This restores a checkpoint trained by ippo_rnn_JAXMARL.py and rolls out the
learned-vs-baseline policy combinations on held-out validation data. It performs
no PPO updates.
"""

from __future__ import annotations

import csv
import functools
import json
import os
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import distrax
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as oxcp
from flax.training import orbax_utils
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

from gymnax_exchange.jaxen.marl_env import MARLEnv
from gymnax_exchange.jaxob.config_io import load_config_from_file
from gymnax_exchange.jaxob.jaxob_config import (
    CONFIG_OBJECT_DICT,
    MultiAgentConfig,
    World_EnvironmentConfig,
)
from gymnax_exchange.jaxrl.MARL.exec_risk_eval_metrics import (
    EXECUTION_FIXED_QUANTS_COMPLEX_ACTION_BUCKETS,
    EXECUTION_RISK_EPISODE_FIELDS,
    completion_rate_from_remaining,
    completion_step_from_remaining,
    execution_action_rates,
)
from gymnax_exchange.jaxrl.MARL.ippo_rnn_JAXMARL import (
    ActorCriticRNN,
    ScannedRNN,
    batchify,
    unbatchify,
)


os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")

EXECUTION_TRAJECTORY_FIELDS = [
    "rho_label",
    "rho_ex",
    "step",
    "mean_quant_left_before_terminal",
    "q25",
    "q75",
    "ci95_low",
    "ci95_high",
    "n",
]


class FixedAction(nn.Module):
    action_dim: int
    actions: Sequence[int]

    @nn.compact
    def __call__(self, hidden: jax.Array, x: Tuple[jax.Array, jax.Array]):
        obs, _done = x
        batch_size = obs.shape[1]
        probs = jnp.zeros((batch_size, int(self.action_dim)), dtype=jnp.float32)
        for action in self.actions:
            probs = probs.at[:, int(action)].set(1.0)
        probs = probs / jnp.maximum(probs.sum(axis=-1, keepdims=True), 1.0)
        pi = distrax.Categorical(probs=probs)
        value = jnp.zeros((1, batch_size), dtype=jnp.float32)
        return hidden, pi, value

    @staticmethod
    def initialize_carry(batch_size: int) -> jax.Array:
        return jnp.zeros((batch_size, 1), dtype=jnp.float32)


def _to_container(x: Any) -> Dict[str, Any]:
    return OmegaConf.to_container(x, resolve=True)  # type: ignore[return-value]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _parse_combos(value: Any, n_agent_types: int) -> List[str]:
    if value is None or value == "":
        combos = ["BB", "LL", "BL", "LB"]
    elif isinstance(value, str):
        combos = [combo.strip().upper() for combo in value.split(",") if combo.strip()]
    else:
        combos = [str(combo).strip().upper() for combo in value]

    for combo in combos:
        if len(combo) != n_agent_types or any(ch not in {"B", "L"} for ch in combo):
            raise ValueError(
                f"Invalid EVAL_COMBOS entry {combo!r}; expected {n_agent_types} chars of B/L."
            )
    return combos


def _checkpoint_step_from_config(config: Dict[str, Any]) -> int:
    step_value = config.get("CHECKPOINT_STEP")
    if step_value is not None and str(step_value).strip().lower() not in {"", "none"}:
        step = int(step_value)
        if step >= 0:
            return step

    restore_step = str(config.get("RESTORE_STEP", "latest")).strip().lower()
    if restore_step not in {"", "none", "latest"}:
        return int(restore_step)
    return -1


def _resolve_eval_period(config: Dict[str, Any]) -> str:
    world_config = config.get("world_config", {})
    env_period = str(world_config.get("timePeriod", "") or "").strip()
    requested_periods = [
        str(config.get("EvalTimePeriod", "") or "").strip(),
        str(config.get("TimePeriod", "") or "").strip(),
    ]
    requested = next((period for period in requested_periods if period), "")

    if requested and env_period and requested != env_period:
        raise ValueError(
            "Eval split mismatch: "
            f"ENV_CONFIG world_config.timePeriod={env_period!r}, "
            f"but TimePeriod/EvalTimePeriod requested {requested!r}. "
            "Use the matching environment JSON or set PERIOD to the same split."
        )

    return requested or env_period or "val"


def _merge_hydra_and_env_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if not config.get("ENV_CONFIG"):
        raise ValueError("ENV_CONFIG must point to an environment JSON.")

    env_config = load_config_from_file(config["ENV_CONFIG"])
    merged = OmegaConf.merge(OmegaConf.create(config), OmegaConf.structured(env_config))
    out = _to_container(merged)

    eval_period = _resolve_eval_period(out)
    out["EvalTimePeriod"] = eval_period
    out["TimePeriod"] = eval_period
    out["world_config"]["timePeriod"] = eval_period
    out["DETERMINISTIC_EVAL"] = _as_bool(out.get("DETERMINISTIC_EVAL", False))
    out["NUM_STEPS_EVAL"] = int(out.get("NUM_STEPS_EVAL", out["NUM_STEPS"]))

    if not out.get("CHECKPOINT_DIR"):
        out["CHECKPOINT_DIR"] = os.path.join(
            out["world_config"]["alphatradePath"],
            "checkpoints",
            "MARLCheckpoints",
            out["RESTORE_PROJECT"],
            out["RESTORE_RUN"],
        )
    out["CHECKPOINT_STEP"] = _checkpoint_step_from_config(out)
    return out


def _create_agent_configs(
    config: Dict[str, Any],
    override_by_agent: Mapping[str, str],
) -> Dict[str, Any]:
    agent_configs: Dict[str, Any] = {}

    for agent_type, cfg_dict in config.get("dict_of_agents_configs", {}).items():
        agent_config_class = CONFIG_OBJECT_DICT[agent_type]
        field_names = {f.name for f in fields(agent_config_class)}
        base_overrides = {k: v for k, v in cfg_dict.items() if k in field_names}

        override_name = override_by_agent.get(agent_type)
        override_dict = config.get(override_name, {}).get(agent_type, {}) if override_name else {}
        chosen_overrides = {k: v for k, v in override_dict.items() if k in field_names}

        agent_configs[agent_type] = agent_config_class(
            **{**base_overrides, **chosen_overrides}
        )

    return agent_configs


def _make_env(config: Dict[str, Any], rng: jax.Array, combo: str) -> Tuple[MARLEnv, Any]:
    agent_names = list(config["dict_of_agents_configs"].keys())
    override_by_agent = {
        agent_name: ("AGENT_CONFIGS" if combo[i] == "L" else "BASELINE_CONFIGS")
        for i, agent_name in enumerate(agent_names)
    }
    agent_configs = _create_agent_configs(config, override_by_agent)

    world_config_kwargs = {
        k: v
        for k, v in config["world_config"].items()
        if hasattr(World_EnvironmentConfig(), k) and k not in {"seed", "timePeriod"}
    }
    ma_config = MultiAgentConfig(
        number_of_agents_per_type=config["NUM_AGENTS_PER_TYPE"],
        dict_of_agents_configs=agent_configs,
        world_config=World_EnvironmentConfig(
            seed=int(config["SEED"]),
            timePeriod=str(config["TimePeriod"]),
            **world_config_kwargs,
        ),
    )
    env = MARLEnv(key=rng, multi_agent_config=ma_config)
    return env, env.default_params


def _linear_schedule(lr: float, config: Dict[str, Any], count: int) -> float:
    num_updates = max(1, int(config.get("NUM_UPDATES", 1)))
    frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / num_updates
    return lr * frac


def _build_empty_learned_states(
    env: MARLEnv,
    config: Dict[str, Any],
    rng: jax.Array,
) -> List[TrainState]:
    train_states: List[TrainState] = []

    for i, _instance in enumerate(env.instance_list):
        network = ActorCriticRNN(env.action_spaces[i].n, config=config)
        rng, init_rng = jax.random.split(rng)
        init_x = (
            jnp.zeros((1, int(config["NUM_ENVS"]), env.observation_spaces[i].shape[0])),
            jnp.zeros((1, int(config["NUM_ENVS"]))),
        )
        init_hstate = ScannedRNN.initialize_carry(
            int(config["NUM_ENVS"]), int(config["GRU_HIDDEN_DIM"])
        )
        params = network.init(init_rng, init_hstate, init_x)

        if config["ANNEAL_LR"][i]:
            schedule = functools.partial(_linear_schedule, float(config["LR"][i]), config)
            tx = optax.chain(
                optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"][i])),
                optax.adam(learning_rate=schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"][i])),
                optax.adam(float(config["LR"][i]), eps=1e-5),
            )

        train_states.append(TrainState.create(apply_fn=network.apply, params=params, tx=tx))

    return train_states


def _build_fixed_action_states(
    env: MARLEnv,
    config: Dict[str, Any],
    rng: jax.Array,
) -> List[TrainState]:
    train_states: List[TrainState] = []

    for i, _instance in enumerate(env.instance_list):
        actions = tuple(int(a) for a in config["FIXED_ACTIONS"][i])
        network = FixedAction(int(env.action_spaces[i].n), actions)
        rng, init_rng = jax.random.split(rng)
        init_x = (
            jnp.zeros((1, int(config["NUM_ENVS"]), env.observation_spaces[i].shape[0])),
            jnp.zeros((1, int(config["NUM_ENVS"]))),
        )
        init_hstate = FixedAction.initialize_carry(int(config["NUM_ACTORS_PERTYPE"][i]))
        params = network.init(init_rng, init_hstate, init_x)
        train_states.append(
            TrainState.create(apply_fn=network.apply, params=params, tx=optax.adam(1.0))
        )

    return train_states


def _metrics_restore_template(
    manager: oxcp.CheckpointManager,
    step: int,
    num_train_states: int,
) -> Dict[str, Any]:
    # Orbax requires the restore item tree to match the stored structure.
    # Checkpoints trained with CALC_EVAL (e.g. Thesis-combo-risk) store
    # metrics={train_rewards, eval_rewards}, others only train_rewards, so
    # mirror whatever the on-disk metrics subtree actually contains.
    default = {"train_rewards": [np.nan for _ in range(num_train_states)]}
    try:
        metadata = manager.item_metadata(step)
        metrics_metadata = metadata.get("metrics") if hasattr(metadata, "get") else None
        if not metrics_metadata:
            return default
        return jax.tree_util.tree_map(lambda _: np.nan, dict(metrics_metadata))
    except Exception as exc:  # fall back to the legacy fixed template
        print(f"[restore] could not read checkpoint metadata ({exc!r}); assuming train_rewards only")
        return default


def _param_shape_index(params: Any) -> List[Tuple[str, Tuple[int, ...]]]:
    flat = jax.tree_util.tree_flatten_with_path(params)[0]
    return sorted((jax.tree_util.keystr(path), tuple(leaf.shape)) for path, leaf in flat)


def _model_restore_reversed(
    manager: oxcp.CheckpointManager,
    step: int,
    target_train_states: List[TrainState],
) -> bool:
    # Older sweep checkpoints (Thesis-mm-risk / Thesis-exec-risk) store the
    # train-state list reversed relative to env.instance_list, while
    # Thesis-combo-risk checkpoints store it in instance order. Detect which
    # by matching per-agent parameter shapes against the on-disk metadata.
    target_shapes = [_param_shape_index(ts.params) for ts in target_train_states]
    try:
        metadata = manager.item_metadata(step)
        model_metadata = metadata.get("model") if hasattr(metadata, "get") else None
        if model_metadata is None:
            raise KeyError("model")
        disk_shapes = [_param_shape_index(st["params"]) for st in model_metadata]
    except Exception as exc:
        print(f"[restore] could not read model metadata ({exc!r}); assuming reversed order")
        return True

    if disk_shapes == list(reversed(target_shapes)):
        return True
    if disk_shapes == target_shapes:
        return False
    raise ValueError(
        "Checkpoint model parameter shapes match neither instance order nor "
        "reversed order. Check GRU_HIDDEN_DIM/FC_DIM_SIZE and the agent "
        f"observation/action spaces.\non-disk: {disk_shapes}\ntarget: {target_shapes}"
    )


def _restore_train_states(
    checkpoint_dir: str,
    checkpoint_step: int,
    target_train_states: List[TrainState],
) -> Tuple[List[TrainState], int]:
    checkpointer = oxcp.PyTreeCheckpointer()
    manager = oxcp.CheckpointManager(checkpoint_dir, checkpointer)

    step = int(checkpoint_step)
    if step < 0:
        step = manager.latest_step()
        if step is None:
            raise FileNotFoundError(f"No checkpoint steps found in {checkpoint_dir}")

    reverse_model = _model_restore_reversed(manager, step, target_train_states)
    print(f"[restore] on-disk model order: {'reversed' if reverse_model else 'instance order'}")
    restore_order_train_states = (
        list(reversed(target_train_states)) if reverse_model else list(target_train_states)
    )
    target = {
        "model": restore_order_train_states,
        "metrics": _metrics_restore_template(manager, step, len(restore_order_train_states)),
    }
    try:
        restored = manager.restore(
            step,
            items=target,
            restore_kwargs={"restore_args": orbax_utils.restore_args_from_target(target)},
        )
    except TypeError:
        restored = manager.restore(step, args=oxcp.args.PyTreeRestore(target))

    if not isinstance(restored, dict) or "model" not in restored:
        raise RuntimeError(
            "Checkpoint restore did not return a {'model': train_states} tree. "
            "Check CHECKPOINT_DIR points to an ippo_rnn_JAXMARL.py checkpoint."
        )

    restored_train_states = list(restored["model"])
    if reverse_model:
        restored_train_states.reverse()
    return restored_train_states, step


def _initial_hstates(config: Dict[str, Any], source: str) -> List[jax.Array]:
    hstates: List[jax.Array] = []
    for i in range(len(config["NUM_AGENTS_PER_TYPE"])):
        num_actors = int(config["NUM_ACTORS_PERTYPE"][i])
        if source == "learned":
            hstates.append(ScannedRNN.initialize_carry(num_actors, int(config["GRU_HIDDEN_DIM"])))
        else:
            hstates.append(FixedAction.initialize_carry(num_actors))
    return hstates


def _initial_dones(config: Dict[str, Any]) -> List[jax.Array]:
    return [
        jnp.zeros((int(num_actors),), dtype=bool)
        for num_actors in config["NUM_ACTORS_PERTYPE"]
    ]


def _evaluate_combo(
    env: MARLEnv,
    env_params: Any,
    train_states: List[TrainState],
    init_hstates: List[jax.Array],
    init_dones: List[jax.Array],
    config: Dict[str, Any],
    rng: jax.Array,
) -> Any:
    num_envs = int(config["NUM_ENVS"])
    num_steps_eval = int(config["NUM_STEPS_EVAL"])
    deterministic = bool(config.get("DETERMINISTIC_EVAL", False))

    reset_rng = jax.random.split(rng, num_envs)
    last_obs, env_state = jax.vmap(env.reset, in_axes=(0, None))(reset_rng, env_params)

    def eval_step(carry, _unused):
        env_state, last_obs, last_done, hstates, rng = carry
        rng, policy_rng = jax.random.split(rng)

        actions = []
        values = []
        log_probs = []
        new_hstates = []

        for i, train_state in enumerate(train_states):
            obs_i = batchify(last_obs[i], int(config["NUM_ACTORS_PERTYPE"][i]))
            ac_in = (obs_i[jnp.newaxis, :], last_done[i][jnp.newaxis, :])
            h_i, pi, value = train_state.apply_fn(train_state.params, hstates[i], ac_in)

            if deterministic and hasattr(pi, "mode"):
                action = pi.mode()
            else:
                policy_rng, subkey = jax.random.split(policy_rng)
                action = pi.sample(seed=subkey)

            values.append(value)
            log_probs.append(pi.log_prob(action))
            new_hstates.append(h_i)
            action = unbatchify(
                action,
                num_envs,
                env.multi_agent_config.number_of_agents_per_type[i],
            )
            actions.append(action.squeeze())

        rng, step_rng = jax.random.split(rng)
        rng_step = jax.random.split(step_rng, num_envs)
        obsv, new_env_state, reward, done, info = jax.vmap(
            env.step, in_axes=(0, 0, 0, None)
        )(rng_step, env_state, actions, env_params)

        transitions = []
        new_done = []
        for i, _train_state in enumerate(train_states):
            done_i = batchify(done["agents"][i], int(config["NUM_ACTORS_PERTYPE"][i])).squeeze()
            new_done.append(done_i)
            info_i = {
                "world": info["world"],
                "agent": jax.tree.map(
                    lambda x: x.reshape(int(config["NUM_ACTORS_PERTYPE"][i]), -1),
                    info["agents"][i],
                ),
            }
            transitions.append(
                {
                    "global_done": jnp.tile(
                        done["__all__"], int(config["NUM_AGENTS_PER_TYPE"][i])
                    ),
                    "done": last_done[i],
                    "action": batchify(actions[i], int(config["NUM_ACTORS_PERTYPE"][i])).squeeze(),
                    "value": values[i].squeeze(),
                    "reward": batchify(reward[i], int(config["NUM_ACTORS_PERTYPE"][i])).squeeze(),
                    "log_prob": log_probs[i].squeeze(),
                    "info": info_i,
                }
            )

        return (new_env_state, obsv, new_done, new_hstates, rng), transitions

    carry = (env_state, last_obs, init_dones, init_hstates, rng)
    _, traj = jax.lax.scan(eval_step, carry, None, length=num_steps_eval)
    return traj


def _tree_to_np(x: Any) -> np.ndarray:
    return np.asarray(jax.device_get(x), dtype=float)


def _step_env_array(x: Any, num_steps: int) -> np.ndarray:
    arr = np.squeeze(_tree_to_np(x))
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        if arr.shape[0] == num_steps:
            return arr.reshape(num_steps, 1)
        return arr.reshape(1, -1)
    if arr.ndim > 2:
        return arr.reshape(arr.shape[0], -1)
    return arr


def _first_existing(info: Dict[str, Any], names: Sequence[str]) -> np.ndarray | None:
    for name in names:
        if name in info:
            return info[name]
    return None


def _nan_float(value: Any) -> float | None:
    value = float(value)
    if np.isfinite(value):
        return value
    return None


def _summary_stats(arr: np.ndarray) -> Dict[str, float | None]:
    arr = np.asarray(arr, dtype=float)
    return {
        "mean": _nan_float(np.nanmean(arr)),
        "std": _nan_float(np.nanstd(arr)),
        "min": _nan_float(np.nanmin(arr)),
        "max": _nan_float(np.nanmax(arr)),
    }


def _action_distribution(actions: Any) -> Dict[str, float]:
    arr = np.asarray(jax.device_get(actions)).reshape(-1)
    if arr.size == 0:
        return {}
    unique_actions, counts = np.unique(arr, return_counts=True)
    total = float(np.sum(counts))
    return {
        str(int(action)): float(count / total * 100.0)
        for action, count in zip(unique_actions, counts)
    }


def _array_column_value(arr: np.ndarray | None, col: int, op: str) -> float | str:
    if arr is None or col >= arr.shape[1]:
        return ""
    values = arr[:, col]
    if op == "sum":
        return float(np.nansum(values))
    if op == "mean":
        return float(np.nanmean(values))
    if op == "std":
        return float(np.nanstd(values))
    if op == "abs_mean":
        return float(np.nanmean(np.abs(values)))
    if op == "abs_max":
        return float(np.nanmax(np.abs(values)))
    if op == "max":
        return float(np.nanmax(values))
    if op == "final":
        return float(values[-1])
    if op == "positive_rate":
        return float(np.nanmean(values > 0))
    if op == "zero_rate":
        return float(np.nanmean(values <= 0))
    if op == "max_drawdown":
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return ""
        running_peak = np.maximum.accumulate(finite)
        return float(np.nanmax(running_peak - finite))
    raise ValueError(f"Unknown op {op}")


def _info_step_array(info: Dict[str, Any], name: str, num_steps: int) -> np.ndarray | None:
    if name not in info:
        return None
    return _step_env_array(info[name], num_steps)


def _diff_arrays(lhs: np.ndarray | None, rhs: np.ndarray | None) -> np.ndarray | None:
    if lhs is None or rhs is None:
        return None
    cols = min(lhs.shape[1], rhs.shape[1])
    return lhs[:, :cols] - rhs[:, :cols]


def _add_stats(target: Dict[str, Any], name: str, arr: np.ndarray | None) -> None:
    if arr is not None:
        target[name] = _summary_stats(arr)


def _max_drawdown_by_episode(arr: np.ndarray) -> np.ndarray:
    values = np.asarray(arr, dtype=float)
    out = []
    for col in range(values.shape[1]):
        finite = values[:, col][np.isfinite(values[:, col])]
        if finite.size == 0:
            out.append(np.nan)
            continue
        running_peak = np.maximum.accumulate(finite)
        out.append(float(np.nanmax(running_peak - finite)))
    return np.asarray(out, dtype=float)


def _write_combo_csv(
    out_dir: Path,
    combo: str,
    checkpoint_step: int,
    rows: List[Dict[str, Any]],
) -> str:
    path = out_dir / f"mm_risk_sweep_baseline_{combo}_episodes_step_{checkpoint_step}.csv"
    fieldnames = [
        "combo",
        "env_index",
        "completed_episode_count",
        "mm_sum_reward",
        "mm_mean_reward",
        "exe_sum_reward",
        "exe_mean_reward",
        "mm_final_portfolio_value",
        "mm_final_total_pnl",
        "mm_mean_inventory",
        "mm_abs_inventory_mean",
        "mm_inventory_std",
        "mm_sum_abs_reward_base",
        "mm_sum_squared_inventory",
        "mm_rho_star_episode",
        "rho_mm",
        "bid_distance_from_best",
        "ask_distance_from_best",
        "quote_skew",
        "posted_bid_price",
        "posted_ask_price",
        "buyQuant",
        "sellQuant",
        "cancel_count",
        "replacement_count",
        "market_share",
        "final_portfolio_value",
        "mean_portfolio_value",
        "std_portfolio_value",
        "max_drawdown_portfolio_value",
        "sum_reward_base_mm",
        "sum_abs_reward_base_mm",
        "sum_risk_penalty_mm",
        "mean_squared_inventory",
        "max_abs_inventory",
        "mean_abs_inventory",
        "no_trade_rate_mm",
        "order_submission_rate_mm",
        "mean_bid_distance_from_best",
        "mean_ask_distance_from_best",
        "mean_quote_skew",
        "mean_market_share",
        "mean_posted_bid_price",
        "mean_posted_ask_price",
        "final_posted_bid_price",
        "final_posted_ask_price",
        "mean_bid_quant",
        "mean_ask_quant",
        "sum_bid_quant",
        "sum_ask_quant",
        "sum_buyQuant",
        "sum_sellQuant",
        "mean_buyQuant",
        "mean_sellQuant",
        "sum_cancel_count",
        "sum_replacement_count",
        "mean_cancel_count",
        "mean_replacement_count",
        "exe_sum_revenue_direction_normalised",
        "exe_mean_revenue_direction_normalised",
        "exe_final_quant_left",
        "exe_sum_doom_quant",
        "exe_terminal_doom_quant",
        *EXECUTION_RISK_EPISODE_FIELDS,
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return str(path)


def _write_execution_trajectory_csv(
    out_dir: Path,
    combo: str,
    checkpoint_step: int,
    rho_label: str,
    rho_ex: float | str,
    quant_left_before_terminal: np.ndarray,
) -> str:
    path = out_dir / f"exec_remaining_trajectory_{combo}_step_{checkpoint_step}.csv"
    arr = np.asarray(quant_left_before_terminal, dtype=float)
    rows = []
    for step in range(arr.shape[0]):
        values = arr[step]
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            mean = q25 = q75 = ci = np.nan
        else:
            mean = float(np.nanmean(finite))
            q25 = float(np.nanquantile(finite, 0.25))
            q75 = float(np.nanquantile(finite, 0.75))
            ci = (
                float(1.96 * np.nanstd(finite, ddof=1) / np.sqrt(finite.size))
                if finite.size > 1
                else 0.0
            )
        rows.append(
            {
                "rho_label": rho_label,
                "rho_ex": rho_ex,
                "step": step,
                "mean_quant_left_before_terminal": mean,
                "q25": q25,
                "q75": q75,
                "ci95_low": mean - ci if np.isfinite(mean) else np.nan,
                "ci95_high": mean + ci if np.isfinite(mean) else np.nan,
                "n": int(finite.size),
            }
        )

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXECUTION_TRAJECTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _summarise_combo(
    traj: Any,
    config: Dict[str, Any],
    combo: str,
    checkpoint_step: int,
    out_dir: Path,
) -> Dict[str, Any]:
    num_steps = int(config["NUM_STEPS_EVAL"])
    agent_names = list(config["dict_of_agents_configs"].keys())
    rewards = [_step_env_array(tr["reward"], num_steps) for tr in traj]
    global_done = _step_env_array(traj[0]["global_done"], num_steps)

    agent_summaries: Dict[str, Any] = {}
    for i, agent_name in enumerate(agent_names):
        agent_summaries[agent_name] = {
            "avg_reward": _nan_float(np.nanmean(rewards[i])),
            "sum_reward_per_episode": _summary_stats(np.nansum(rewards[i], axis=0)),
            "action_distribution_pct": _action_distribution(traj[i]["action"]),
        }

    mm_index = agent_names.index("MarketMaking") if "MarketMaking" in agent_names else None
    ex_index = agent_names.index("Execution") if "Execution" in agent_names else None

    mm_info = traj[mm_index]["info"]["agent"] if mm_index is not None else {}
    ex_info = traj[ex_index]["info"]["agent"] if ex_index is not None else {}

    mm_portfolio = _info_step_array(mm_info, "reward_portfolio_value", num_steps)
    mm_total_pnl = _info_step_array(mm_info, "total_PnL", num_steps)
    mm_inventory = _info_step_array(mm_info, "inventory", num_steps)
    reward_base_mm = _info_step_array(mm_info, "reward_base_mm", num_steps)
    risk_penalty_mm = _info_step_array(mm_info, "risk_penalty_mm", num_steps)
    squared_inventory = _info_step_array(mm_info, "squared_inventory", num_steps)
    abs_inventory = _info_step_array(mm_info, "abs_inventory", num_steps)
    rho_mm_logged = _info_step_array(mm_info, "rho_mm", num_steps)
    market_share = _info_step_array(mm_info, "market_share", num_steps)
    bid_distance = _info_step_array(mm_info, "bid_distance_from_best", num_steps)
    ask_distance = _info_step_array(mm_info, "ask_distance_from_best", num_steps)
    quote_skew = _info_step_array(mm_info, "quote_skew", num_steps)
    if quote_skew is None:
        quote_skew = _diff_arrays(ask_distance, bid_distance)
    posted_bid_price = _info_step_array(mm_info, "posted_bid_price", num_steps)
    posted_ask_price = _info_step_array(mm_info, "posted_ask_price", num_steps)
    bid_quant = _info_step_array(mm_info, "bid_quant", num_steps)
    ask_quant = _info_step_array(mm_info, "ask_quant", num_steps)
    buy_quant = _info_step_array(mm_info, "buyQuant", num_steps)
    sell_quant = _info_step_array(mm_info, "sellQuant", num_steps)
    cancel_count = _info_step_array(mm_info, "cancel_count", num_steps)
    replacement_count = _info_step_array(mm_info, "replacement_count", num_steps)

    exe_revenue = _first_existing(ex_info, ["revenue_direction_normalised", "slippage"])
    exe_revenue_arr = _step_env_array(exe_revenue, num_steps) if exe_revenue is not None else None
    exe_quant_left = (
        _step_env_array(ex_info["quant_left"], num_steps) if "quant_left" in ex_info else None
    )
    exe_quant_left_before_terminal = (
        _step_env_array(ex_info["quant_left_before_terminal"], num_steps)
        if "quant_left_before_terminal" in ex_info
        else None
    )
    exe_doom_quant = (
        _step_env_array(ex_info["doom_quant"], num_steps) if "doom_quant" in ex_info else None
    )
    reward_base_ex = _info_step_array(ex_info, "reward_base_ex", num_steps)
    risk_penalty_ex = _info_step_array(ex_info, "risk_penalty_ex", num_steps)
    reward_ex_unscaled = (
        reward_base_ex + risk_penalty_ex
        if reward_base_ex is not None and risk_penalty_ex is not None
        else _info_step_array(ex_info, "reward", num_steps)
    )
    squared_remaining_qty = _info_step_array(ex_info, "squared_remaining_qty", num_steps)
    rho_ex_logged = _info_step_array(ex_info, "rho_ex", num_steps)
    exe_action_arr = (
        _step_env_array(traj[ex_index]["action"], num_steps) if ex_index is not None else None
    )

    extra_metrics: Dict[str, Any] = {}
    if mm_portfolio is not None:
        extra_metrics["mm_final_portfolio_value"] = _summary_stats(mm_portfolio[-1])
        extra_metrics["mm_portfolio_value"] = _summary_stats(mm_portfolio)
        extra_metrics["mm_max_drawdown_portfolio_value"] = _summary_stats(
            _max_drawdown_by_episode(mm_portfolio)
        )
    if mm_total_pnl is not None:
        extra_metrics["mm_final_total_pnl"] = _summary_stats(mm_total_pnl[-1])
    if mm_inventory is not None:
        extra_metrics["mm_inventory"] = _summary_stats(mm_inventory)
        extra_metrics["mm_abs_inventory"] = _summary_stats(np.abs(mm_inventory))
    if reward_base_mm is not None:
        extra_metrics["mm_sum_reward_base"] = _summary_stats(np.nansum(reward_base_mm, axis=0))
    if risk_penalty_mm is not None:
        extra_metrics["mm_sum_risk_penalty"] = _summary_stats(np.nansum(risk_penalty_mm, axis=0))
    if squared_inventory is not None:
        extra_metrics["mm_mean_squared_inventory"] = _summary_stats(
            np.nanmean(squared_inventory, axis=0)
        )
    _add_stats(extra_metrics, "mm_rho_logged", rho_mm_logged)
    _add_stats(extra_metrics, "mm_market_share", market_share)
    _add_stats(extra_metrics, "mm_bid_distance_from_best", bid_distance)
    _add_stats(extra_metrics, "mm_ask_distance_from_best", ask_distance)
    _add_stats(extra_metrics, "mm_quote_skew", quote_skew)
    _add_stats(extra_metrics, "mm_posted_bid_price", posted_bid_price)
    _add_stats(extra_metrics, "mm_posted_ask_price", posted_ask_price)
    _add_stats(extra_metrics, "mm_bid_quant", bid_quant)
    _add_stats(extra_metrics, "mm_ask_quant", ask_quant)
    _add_stats(extra_metrics, "mm_buy_quant", buy_quant)
    _add_stats(extra_metrics, "mm_sell_quant", sell_quant)
    _add_stats(extra_metrics, "mm_cancel_count", cancel_count)
    _add_stats(extra_metrics, "mm_replacement_count", replacement_count)
    if replacement_count is not None:
        extra_metrics["mm_no_trade_rate"] = _summary_stats(np.nanmean(replacement_count <= 0, axis=0))
        extra_metrics["mm_order_submission_rate"] = _summary_stats(
            np.nanmean(replacement_count > 0, axis=0)
        )
    if exe_revenue_arr is not None:
        extra_metrics["exe_sum_revenue_direction_normalised"] = _summary_stats(
            np.nansum(exe_revenue_arr, axis=0)
        )
        extra_metrics["exe_mean_step_revenue_direction_normalised"] = _summary_stats(
            exe_revenue_arr
        )
    if exe_quant_left is not None:
        extra_metrics["exe_final_quant_left"] = _summary_stats(exe_quant_left[-1])
    if exe_doom_quant is not None:
        extra_metrics["exe_sum_doom_quant"] = _summary_stats(np.nansum(exe_doom_quant, axis=0))
        extra_metrics["exe_terminal_doom_quant"] = _summary_stats(exe_doom_quant[-1])
    if reward_base_ex is not None:
        extra_metrics["exe_sum_reward_base"] = _summary_stats(
            np.nansum(reward_base_ex, axis=0)
        )
    if risk_penalty_ex is not None:
        extra_metrics["exe_sum_risk_penalty"] = _summary_stats(
            np.nansum(risk_penalty_ex, axis=0)
        )
    if reward_ex_unscaled is not None:
        extra_metrics["exe_sum_reward_unscaled"] = _summary_stats(
            np.nansum(reward_ex_unscaled, axis=0)
        )
    if squared_remaining_qty is not None:
        extra_metrics["exe_sum_squared_remaining_qty"] = _summary_stats(
            np.nansum(squared_remaining_qty, axis=0)
        )
        extra_metrics["exe_mean_squared_remaining_qty"] = _summary_stats(
            np.nanmean(squared_remaining_qty, axis=0)
        )
    if exe_quant_left_before_terminal is not None:
        extra_metrics["exe_final_quant_left_before_terminal"] = _summary_stats(
            exe_quant_left_before_terminal[-1]
        )
        completion_rates = np.asarray(
            [
                completion_rate_from_remaining(exe_quant_left_before_terminal, env_idx)
                for env_idx in range(exe_quant_left_before_terminal.shape[1])
            ],
            dtype=float,
        )
        extra_metrics["exe_completion_rate"] = _summary_stats(completion_rates)
    _add_stats(extra_metrics, "exe_rho_logged", rho_ex_logged)

    rho_summary = None
    rho_episode = None
    if combo == "LL" and reward_base_mm is not None and squared_inventory is not None:
        ep_abs_base_reward = np.nansum(np.abs(reward_base_mm), axis=0)
        ep_q2 = np.nansum(squared_inventory, axis=0)
        eps = float(config.get("RHO_STAR_EPS", 1e-12))
        valid = np.isfinite(ep_abs_base_reward) & np.isfinite(ep_q2) & (ep_q2 > eps)
        if np.any(valid):
            rho_episode = ep_abs_base_reward / (ep_q2 + eps)
            rho_ratio_of_means = float(
                np.nanmean(ep_abs_base_reward[valid]) / (np.nanmean(ep_q2[valid]) + eps)
            )
            rho_summary = {
                "rho_mm_star_primary": rho_ratio_of_means,
                "rho_mm_star_ratio_of_means": rho_ratio_of_means,
                "rho_mm_star_mean_episode_ratio": float(np.nanmean(rho_episode[valid])),
                "rho_mm_star_median_episode_ratio": float(np.nanmedian(rho_episode[valid])),
                "numerator_mean_ep_sum_abs_reward_base_mm": float(
                    np.nanmean(ep_abs_base_reward[valid])
                ),
                "denominator_mean_ep_sum_squared_inventory": float(np.nanmean(ep_q2[valid])),
                "valid_episode_count": int(np.sum(valid)),
                "total_episode_count": int(ep_q2.shape[0]),
                "sweep_values": {
                    "rho_0": 0.0,
                    "rho_0p25_star": float(0.25 * rho_ratio_of_means),
                    "rho_1_star": rho_ratio_of_means,
                    "rho_4_star": float(4.0 * rho_ratio_of_means),
                },
            }

    num_envs = max(arr.shape[1] for arr in rewards)
    learned_mm_cfg = config.get("AGENT_CONFIGS", {}).get("MarketMaking", {})
    configured_rho_mm = learned_mm_cfg.get("rho_mm", "")
    learned_ex_cfg = config.get("AGENT_CONFIGS", {}).get("Execution", {})
    configured_rho_ex = learned_ex_cfg.get("rho_ex", "")
    use_exec_action_buckets = (
        ex_index is not None
        and combo[ex_index] == "L"
        and learned_ex_cfg.get("action_space") == "fixed_quants_complex"
        and exe_action_arr is not None
    )

    rows = []
    for env_idx in range(num_envs):
        final_portfolio_value = _array_column_value(mm_portfolio, env_idx, "final")
        mean_portfolio_value = _array_column_value(mm_portfolio, env_idx, "mean")
        std_portfolio_value = _array_column_value(mm_portfolio, env_idx, "std")
        mean_abs_inventory = (
            _array_column_value(abs_inventory, env_idx, "mean")
            if abs_inventory is not None
            else _array_column_value(mm_inventory, env_idx, "abs_mean")
        )
        max_abs_inventory = (
            _array_column_value(abs_inventory, env_idx, "max")
            if abs_inventory is not None
            else _array_column_value(mm_inventory, env_idx, "abs_max")
        )
        sum_buy_quant = _array_column_value(buy_quant, env_idx, "sum")
        sum_sell_quant = _array_column_value(sell_quant, env_idx, "sum")
        sum_cancel_count = _array_column_value(cancel_count, env_idx, "sum")
        sum_replacement_count = _array_column_value(replacement_count, env_idx, "sum")
        mean_market_share = _array_column_value(market_share, env_idx, "mean")
        exec_action_rates = (
            execution_action_rates(exe_action_arr[:, env_idx])
            if use_exec_action_buckets and env_idx < exe_action_arr.shape[1]
            else {name: "" for name in EXECUTION_FIXED_QUANTS_COMPLEX_ACTION_BUCKETS}
        )
        row = {
            "combo": combo,
            "env_index": env_idx,
            "completed_episode_count": _array_column_value(global_done, env_idx, "sum"),
            "mm_sum_reward": _array_column_value(rewards[mm_index], env_idx, "sum")
            if mm_index is not None
            else "",
            "mm_mean_reward": _array_column_value(rewards[mm_index], env_idx, "mean")
            if mm_index is not None
            else "",
            "exe_sum_reward": _array_column_value(rewards[ex_index], env_idx, "sum")
            if ex_index is not None
            else "",
            "exe_mean_reward": _array_column_value(rewards[ex_index], env_idx, "mean")
            if ex_index is not None
            else "",
            "mm_final_portfolio_value": final_portfolio_value,
            "mm_final_total_pnl": _array_column_value(mm_total_pnl, env_idx, "final"),
            "mm_mean_inventory": _array_column_value(mm_inventory, env_idx, "mean"),
            "mm_abs_inventory_mean": _array_column_value(mm_inventory, env_idx, "abs_mean"),
            "mm_inventory_std": _array_column_value(mm_inventory, env_idx, "std"),
            "mm_sum_abs_reward_base": _array_column_value(
                np.abs(reward_base_mm) if reward_base_mm is not None else None,
                env_idx,
                "sum",
            ),
            "mm_sum_squared_inventory": _array_column_value(
                squared_inventory, env_idx, "sum"
            ),
            "rho_mm": configured_rho_mm
            if configured_rho_mm != ""
            else _array_column_value(rho_mm_logged, env_idx, "final"),
            "bid_distance_from_best": _array_column_value(bid_distance, env_idx, "mean"),
            "ask_distance_from_best": _array_column_value(ask_distance, env_idx, "mean"),
            "quote_skew": _array_column_value(quote_skew, env_idx, "mean"),
            "posted_bid_price": _array_column_value(posted_bid_price, env_idx, "mean"),
            "posted_ask_price": _array_column_value(posted_ask_price, env_idx, "mean"),
            "buyQuant": sum_buy_quant,
            "sellQuant": sum_sell_quant,
            "cancel_count": sum_cancel_count,
            "replacement_count": sum_replacement_count,
            "market_share": mean_market_share,
            "final_portfolio_value": final_portfolio_value,
            "mean_portfolio_value": mean_portfolio_value,
            "std_portfolio_value": std_portfolio_value,
            "max_drawdown_portfolio_value": _array_column_value(
                mm_portfolio, env_idx, "max_drawdown"
            ),
            "sum_reward_base_mm": _array_column_value(reward_base_mm, env_idx, "sum"),
            "sum_abs_reward_base_mm": _array_column_value(
                np.abs(reward_base_mm) if reward_base_mm is not None else None,
                env_idx,
                "sum",
            ),
            "sum_risk_penalty_mm": _array_column_value(risk_penalty_mm, env_idx, "sum"),
            "mean_squared_inventory": _array_column_value(
                squared_inventory, env_idx, "mean"
            ),
            "max_abs_inventory": max_abs_inventory,
            "mean_abs_inventory": mean_abs_inventory,
            "no_trade_rate_mm": _array_column_value(
                replacement_count, env_idx, "zero_rate"
            ),
            "order_submission_rate_mm": _array_column_value(
                replacement_count, env_idx, "positive_rate"
            ),
            "mean_bid_distance_from_best": _array_column_value(
                bid_distance, env_idx, "mean"
            ),
            "mean_ask_distance_from_best": _array_column_value(
                ask_distance, env_idx, "mean"
            ),
            "mean_quote_skew": _array_column_value(quote_skew, env_idx, "mean"),
            "mean_market_share": mean_market_share,
            "mean_posted_bid_price": _array_column_value(
                posted_bid_price, env_idx, "mean"
            ),
            "mean_posted_ask_price": _array_column_value(
                posted_ask_price, env_idx, "mean"
            ),
            "final_posted_bid_price": _array_column_value(
                posted_bid_price, env_idx, "final"
            ),
            "final_posted_ask_price": _array_column_value(
                posted_ask_price, env_idx, "final"
            ),
            "mean_bid_quant": _array_column_value(bid_quant, env_idx, "mean"),
            "mean_ask_quant": _array_column_value(ask_quant, env_idx, "mean"),
            "sum_bid_quant": _array_column_value(bid_quant, env_idx, "sum"),
            "sum_ask_quant": _array_column_value(ask_quant, env_idx, "sum"),
            "sum_buyQuant": sum_buy_quant,
            "sum_sellQuant": sum_sell_quant,
            "mean_buyQuant": _array_column_value(buy_quant, env_idx, "mean"),
            "mean_sellQuant": _array_column_value(sell_quant, env_idx, "mean"),
            "sum_cancel_count": sum_cancel_count,
            "sum_replacement_count": sum_replacement_count,
            "mean_cancel_count": _array_column_value(cancel_count, env_idx, "mean"),
            "mean_replacement_count": _array_column_value(
                replacement_count, env_idx, "mean"
            ),
            "exe_sum_revenue_direction_normalised": _array_column_value(
                exe_revenue_arr, env_idx, "sum"
            ),
            "exe_mean_revenue_direction_normalised": _array_column_value(
                exe_revenue_arr, env_idx, "mean"
            ),
            "exe_final_quant_left": _array_column_value(exe_quant_left, env_idx, "final"),
            "exe_sum_doom_quant": _array_column_value(exe_doom_quant, env_idx, "sum"),
            "exe_terminal_doom_quant": _array_column_value(
                exe_doom_quant, env_idx, "final"
            ),
            "rho_ex": configured_rho_ex
            if configured_rho_ex != ""
            else _array_column_value(rho_ex_logged, env_idx, "final"),
            "sum_reward_base_ex": _array_column_value(reward_base_ex, env_idx, "sum"),
            "sum_risk_penalty_ex": _array_column_value(risk_penalty_ex, env_idx, "sum"),
            "sum_reward_ex": _array_column_value(reward_ex_unscaled, env_idx, "sum"),
            "sum_slippage": _array_column_value(exe_revenue_arr, env_idx, "sum"),
            "mean_slippage": _array_column_value(exe_revenue_arr, env_idx, "mean"),
            "std_slippage": _array_column_value(exe_revenue_arr, env_idx, "std"),
            "sum_squared_remaining_qty": _array_column_value(
                squared_remaining_qty, env_idx, "sum"
            ),
            "mean_squared_remaining_qty": _array_column_value(
                squared_remaining_qty, env_idx, "mean"
            ),
            "final_quant_left_before_terminal": _array_column_value(
                exe_quant_left_before_terminal, env_idx, "final"
            ),
            "terminal_doom_quant": _array_column_value(
                exe_doom_quant, env_idx, "final"
            ),
            "completion_step": completion_step_from_remaining(
                exe_quant_left_before_terminal, env_idx
            ),
            "completion_rate": completion_rate_from_remaining(
                exe_quant_left_before_terminal, env_idx
            ),
            **exec_action_rates,
        }
        if rho_episode is not None and env_idx < rho_episode.shape[0]:
            row["mm_rho_star_episode"] = float(rho_episode[env_idx])
        rows.append(row)

    csv_path = _write_combo_csv(out_dir, combo, checkpoint_step, rows)

    trajectory_csv = None
    export_exec_trajectory = _as_bool(config.get("EXPORT_EXEC_TRAJECTORY", False))
    export_exec_trajectory_combo = str(
        config.get("EXPORT_EXEC_TRAJECTORY_COMBO", "LL")
    ).upper()
    if export_exec_trajectory and combo == export_exec_trajectory_combo:
        if exe_quant_left_before_terminal is None:
            raise ValueError(
                "EXPORT_EXEC_TRAJECTORY=True but Execution info does not contain "
                "quant_left_before_terminal."
            )
        rho_ex_for_trajectory = (
            configured_rho_ex
            if configured_rho_ex != ""
            else _array_column_value(rho_ex_logged, 0, "final")
        )
        trajectory_csv = _write_execution_trajectory_csv(
            out_dir=out_dir,
            combo=combo,
            checkpoint_step=checkpoint_step,
            rho_label=str(config.get("RESTORE_RUN", "")),
            rho_ex=rho_ex_for_trajectory,
            quant_left_before_terminal=exe_quant_left_before_terminal,
        )

    return {
        "combo": combo,
        "agent_metrics": agent_summaries,
        "completed_global_dones": int(np.nansum(global_done)),
        "extra_metrics": extra_metrics,
        "rho_mm_star": rho_summary,
        "episode_csv": csv_path,
        "execution_trajectory_csv": trajectory_csv,
    }


def _write_summary(
    combo_summaries: Dict[str, Any],
    config: Dict[str, Any],
    checkpoint_step: int,
    out_dir: Path,
) -> str:
    summary = {
        "schema_version": 1,
        "purpose": "mm_risk_sweep_frozen_checkpoint_baseline_eval",
        "checkpoint_dir": config["CHECKPOINT_DIR"],
        "checkpoint_step": int(checkpoint_step),
        "restore_project": config.get("RESTORE_PROJECT"),
        "restore_run": config.get("RESTORE_RUN"),
        "restore_step": config.get("RESTORE_STEP"),
        "env_config": config.get("ENV_CONFIG"),
        "time_period": config.get("TimePeriod"),
        "eval_combos": list(combo_summaries.keys()),
        "deterministic_eval": bool(config.get("DETERMINISTIC_EVAL", False)),
        "num_envs": int(config["NUM_ENVS"]),
        "num_steps_eval": int(config["NUM_STEPS_EVAL"]),
        "agent_order": list(config["dict_of_agents_configs"].keys()),
        "learned_agent_configs": config.get("AGENT_CONFIGS", {}),
        "baseline_agent_configs": config.get("BASELINE_CONFIGS", {}),
        "combo_results": combo_summaries,
    }
    path = out_dir / f"mm_risk_sweep_baseline_summary_step_{checkpoint_step}.json"
    with path.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print("[mm-risk baseline eval] wrote", path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return str(path)


@hydra.main(
    version_base="1.3",
    config_path="../../../config/rl_configs",
    config_name="eval_mm_risk_sweep_baseline",
)
def main(cfg) -> None:
    config = _merge_hydra_and_env_config(_to_container(cfg))
    agent_names = list(config["dict_of_agents_configs"].keys())
    combos = _parse_combos(config.get("EVAL_COMBOS"), len(agent_names))

    config["NUM_ACTORS_PERTYPE"] = [
        int(n) * int(config["NUM_ENVS"]) for n in config["NUM_AGENTS_PER_TYPE"]
    ]
    config["NUM_ACTORS_TOTAL"] = sum(config["NUM_ACTORS_PERTYPE"])

    rng = jax.random.PRNGKey(int(config["SEED"]))
    rng, bb_env_rng, ll_env_rng, baseline_init_rng, learned_init_rng = jax.random.split(rng, 5)

    env_cache: Dict[str, Tuple[MARLEnv, Any]] = {}
    env_cache["BB"] = _make_env(config, bb_env_rng, "BB")
    env_cache["LL"] = _make_env(config, ll_env_rng, "LL")

    baseline_train_states = _build_fixed_action_states(
        env_cache["BB"][0], config, baseline_init_rng
    )
    target_train_states = _build_empty_learned_states(
        env_cache["LL"][0], config, learned_init_rng
    )
    learned_train_states, restored_step = _restore_train_states(
        checkpoint_dir=config["CHECKPOINT_DIR"],
        checkpoint_step=int(config["CHECKPOINT_STEP"]),
        target_train_states=target_train_states,
    )

    print(f"[mm-risk baseline eval] restored checkpoint step {restored_step}")
    print("[mm-risk baseline eval] eval timePeriod:", config.get("TimePeriod"))
    print("[mm-risk baseline eval] agent order:", agent_names)
    print("[mm-risk baseline eval] combos:", combos)

    out_dir = Path(config.get("OUTPUT_DIR", "results/mm_risk_sweep_baseline"))
    out_dir.mkdir(parents=True, exist_ok=True)

    combo_summaries: Dict[str, Any] = {}
    for combo in combos:
        rng, combo_env_rng, combo_eval_rng = jax.random.split(rng, 3)
        if combo not in env_cache:
            env_cache[combo] = _make_env(config, combo_env_rng, combo)
        env, env_params = env_cache[combo]

        train_states: List[TrainState] = []
        init_hstates: List[jax.Array] = []
        baseline_hstates = _initial_hstates(config, "baseline")
        learned_hstates = _initial_hstates(config, "learned")
        for i, choice in enumerate(combo):
            if choice == "L":
                train_states.append(learned_train_states[i])
                init_hstates.append(learned_hstates[i])
            else:
                train_states.append(baseline_train_states[i])
                init_hstates.append(baseline_hstates[i])

        print(f"[mm-risk baseline eval] evaluating combo {combo}")
        traj = _evaluate_combo(
            env=env,
            env_params=env_params,
            train_states=train_states,
            init_hstates=init_hstates,
            init_dones=_initial_dones(config),
            config=config,
            rng=combo_eval_rng,
        )
        combo_summaries[combo] = _summarise_combo(
            traj=traj,
            config=config,
            combo=combo,
            checkpoint_step=restored_step,
            out_dir=out_dir,
        )

    _write_summary(combo_summaries, config, restored_step, out_dir)


if __name__ == "__main__":
    main()
