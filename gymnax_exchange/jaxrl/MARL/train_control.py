"""Stop-early and restore helpers for ``ippo_rnn_JAXMARL.py``.

Added for the stop-quoting study. Nothing here changes a run that does not
set one of the new config keys.

New config keys, all optional:

``STOP_AFTER_UPDATES``
    End training after this many PPO updates in total. ``NUM_UPDATES`` stays
    at the full length, because the learning-rate schedule divides by it. A
    run stopped after 250 updates is therefore the first 250 updates of the
    full run, not a shorter run with a faster schedule.

``RESTORE_CHECKPOINT_DIR``
    Checkpoint directory of an earlier run (the folder that holds the
    numbered step folders).

``RESTORE_STEP``
    Step to load. Empty, ``latest`` or a negative number means the newest.

``RESTORE_MODE``
    ``full`` (default) continues a run: parameters, optimizer state and the
    update counter are taken from the checkpoint, so the learning-rate
    schedule goes on where it was. The environment is reset with a random
    stream derived from the seed and the restored update, so the continued
    run is a valid continuation but not bit-identical to an uninterrupted
    one.
    ``weights`` warm-starts a new run: only the network parameters are taken.
    The optimizer, the learning-rate schedule and the update counter start
    from zero.

``CHECKPOINT_KEEP_PERIOD``
    Checkpoints at multiples of this number are never deleted. Defaults to
    ``NUM_UPDATES // 2``, the behaviour before this change. The checkpoint
    at the last update of a run and the checkpoint a run was continued from
    are kept as well.

``RESTORE_ALLOW_UNVERIFIED``
    A ``full`` restore compares the settings of the earlier run, stored in
    ``run_signature.json`` next to its checkpoints, with the current ones and
    refuses to continue on a difference. Checkpoints written before this
    change have no such file; set this key to true to continue from one.

Two guards protect against runs that look fine and are not:

* Orbax skips a save, without an error, when the folder already holds an
  equal or higher step. ``check_checkpoint_dir`` refuses to train into such
  a folder, and the training script checks that every save happened.
* ``check_run_signature`` refuses a ``full`` restore into a run with another
  seed, penalty, learning rate or schedule length.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import numpy as np
import orbax.checkpoint as oxcp
from flax.training import orbax_utils

RESTORE_MODES = ("full", "weights")
SIGNATURE_FILE = "run_signature.json"


def parse_optional_int(value: Any) -> Optional[int]:
    """Read an optional integer that may arrive as None, '', 'null' or 'latest'."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "none", "null", "latest"}:
            return None
        return int(text)
    return int(value)


def resolve_final_update(num_updates: int, stop_after: Any) -> int:
    """Number of updates after which the training loop ends."""
    num_updates = int(num_updates)
    stop = parse_optional_int(stop_after)
    if stop is None:
        return num_updates
    if stop <= 0:
        raise ValueError(f"STOP_AFTER_UPDATES must be positive, got {stop}")
    return min(stop, num_updates)


def resolve_keep_period(num_updates: int, configured: Any) -> Optional[int]:
    """Checkpoint keep period: the configured value, else NUM_UPDATES // 2."""
    period = parse_optional_int(configured)
    if period is None:
        period = int(num_updates) // 2
    if period <= 0:
        return None
    return period


def make_should_keep_fn(
    keep_period: Optional[int], always_keep: Iterable[int] = ()
) -> Callable[[int], bool]:
    """Steps that the checkpoint manager must never delete.

    Multiples of the keep period, plus the listed steps: the last update of
    this run and, for a continued run, the step it was continued from.
    """
    keep = {int(step) for step in always_keep if step is not None and int(step) > 0}

    def should_keep(step: int) -> bool:
        step = int(step)
        if step in keep:
            return True
        return bool(keep_period) and step % int(keep_period) == 0

    return should_keep


def _is_blank(value: Any) -> bool:
    return value is None or str(value).strip().lower() in {"", "none", "null"}


def _same_dir(a: Any, b: Any) -> bool:
    if _is_blank(a) or _is_blank(b):
        return False
    return os.path.realpath(str(a)) == os.path.realpath(str(b))


def check_checkpoint_dir(
    checkpoint_dir: str,
    existing_steps: Iterable[int],
    start_update: int,
    restore_dir: Any = None,
) -> None:
    """Refuse to train into a folder whose checkpoints would block the saves.

    Orbax returns False from ``save`` and writes nothing when the folder
    already holds an equal or higher step. The only safe non-empty folder is
    the one a run is continued in, from its newest checkpoint.
    """
    steps = sorted(int(step) for step in existing_steps)
    if not steps:
        return
    latest = steps[-1]
    if int(start_update) > 0 and _same_dir(checkpoint_dir, restore_dir) and latest == int(start_update):
        return
    raise RuntimeError(
        f"Checkpoint folder {checkpoint_dir} already holds steps up to {latest}, and this "
        f"run would start saving at step {int(start_update) + 1}. Orbax would skip those "
        "saves silently. Use a new RUN_NAME, or continue the run in its own folder from "
        "its latest checkpoint (RESTORE_MODE=full, RESTORE_STEP=latest)."
    )


def run_signature(config: Dict[str, Any], agent_configs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The settings that must not change between a run and its continuation."""
    signature: Dict[str, Any] = {
        key: config.get(key)
        for key in (
            "SEED", "NUM_UPDATES", "NUM_ENVS", "NUM_STEPS", "NUM_MINIBATCHES",
            "UPDATE_EPOCHS", "LR", "ANNEAL_LR", "NUM_AGENTS_PER_TYPE",
        )
    }
    for name, agent_config in sorted((agent_configs or {}).items()):
        for field in ("inv_penalty", "rho_mm", "rho_ex", "zeta_ex"):
            if hasattr(agent_config, field):
                signature[f"{name}.{field}"] = getattr(agent_config, field)
    # Through JSON, so that a stored and a fresh signature compare equal.
    return json.loads(json.dumps(signature, default=float))


def write_run_signature(checkpoint_dir: str, signature: Dict[str, Any]) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(os.path.join(checkpoint_dir, SIGNATURE_FILE), "w") as handle:
        json.dump(signature, handle, indent=2, sort_keys=True)


def check_run_signature(
    restore_dir: str, signature: Dict[str, Any], allow_unverified: Any = False
) -> None:
    """Refuse a ``full`` restore whose source run had other settings."""
    path = os.path.join(str(restore_dir), SIGNATURE_FILE)
    allow = str(allow_unverified).strip().lower() in {"1", "true", "yes"}
    if not os.path.exists(path):
        if allow:
            print(f"[restore] no {SIGNATURE_FILE} in {restore_dir}; continuing unverified as requested")
            return
        raise RuntimeError(
            f"{restore_dir} has no {SIGNATURE_FILE}, so the settings of that run cannot be "
            "compared with this one. Set RESTORE_ALLOW_UNVERIFIED=true to continue anyway, "
            "or use RESTORE_MODE=weights for a warm start."
        )
    with open(path) as handle:
        stored = json.load(handle)
    differences = {
        key: (stored.get(key), signature.get(key))
        for key in sorted(set(stored) | set(signature))
        if stored.get(key) != signature.get(key)
    }
    if differences:
        lines = "\n".join(f"  {key}: checkpoint {a!r}, this run {b!r}" for key, (a, b) in differences.items())
        raise RuntimeError(
            "RESTORE_MODE=full continues a run, but the settings differ from the run that "
            f"wrote {restore_dir}:\n{lines}\nUse RESTORE_MODE=weights for a warm start."
        )


def resolve_restore_mode(value: Any) -> str:
    mode = "full" if value is None or str(value).strip() == "" else str(value).strip().lower()
    if mode not in RESTORE_MODES:
        raise ValueError(f"RESTORE_MODE must be one of {RESTORE_MODES}, got {value!r}")
    return mode


def _param_shape_index(params: Any) -> List[Tuple[str, Tuple[int, ...]]]:
    flat = jax.tree_util.tree_flatten_with_path(params)[0]
    return sorted((jax.tree_util.keystr(path), tuple(leaf.shape)) for path, leaf in flat)


def _metrics_restore_template(
    manager: oxcp.CheckpointManager, step: int, num_train_states: int
) -> Dict[str, Any]:
    # Orbax wants the restore tree to match what is on disk. Runs with
    # CALC_EVAL store eval_rewards next to train_rewards, others do not.
    default = {"train_rewards": [np.nan for _ in range(num_train_states)]}
    try:
        metadata = manager.item_metadata(step)
        metrics_metadata = metadata.get("metrics") if hasattr(metadata, "get") else None
        if not metrics_metadata:
            return default
        return jax.tree_util.tree_map(lambda _: np.nan, dict(metrics_metadata))
    except Exception as exc:  # noqa: BLE001 - fall back to the plain layout
        print(f"[restore] could not read metrics metadata ({exc!r}); assuming train_rewards only")
        return default


def _on_disk_order_is_reversed(
    manager: oxcp.CheckpointManager, step: int, target_train_states: Sequence[Any]
) -> bool:
    """Tell whether the stored train-state list is reversed.

    Thesis-mm-risk and Thesis-exec-risk checkpoints hold the list reversed
    relative to ``env.instance_list``; Thesis-combo-risk and everything the
    current training script writes hold it in instance order. The two agent
    networks differ in shape, so the order can be read from the metadata.
    Unlike the evaluation scripts this raises when the order cannot be read:
    training on swapped networks would run and be silently wrong.
    """
    target_shapes = [_param_shape_index(ts.params) for ts in target_train_states]
    metadata = manager.item_metadata(step)
    model_metadata = metadata.get("model") if hasattr(metadata, "get") else None
    if model_metadata is None:
        raise ValueError("Checkpoint has no 'model' entry; not an ippo_rnn_JAXMARL.py checkpoint.")
    disk_shapes = [_param_shape_index(st["params"]) for st in model_metadata]

    in_order = disk_shapes == target_shapes
    reversed_order = disk_shapes == list(reversed(target_shapes))
    if in_order and reversed_order and len(target_shapes) > 1:
        raise ValueError(
            "The agent networks have identical shapes, so the order of the stored "
            "train states cannot be checked. Refusing to restore."
        )
    if in_order:
        return False
    if reversed_order:
        return True
    raise ValueError(
        "Checkpoint parameter shapes match neither instance order nor reversed order. "
        "Check GRU_HIDDEN_DIM, FC_DIM_SIZE and the observation and action spaces.\n"
        f"on disk: {disk_shapes}\nexpected: {target_shapes}"
    )


def restore_train_states(
    checkpoint_dir: str,
    checkpoint_step: Any,
    target_train_states: Sequence[Any],
) -> Tuple[List[Any], int]:
    """Load the train states of one checkpoint, in ``env.instance_list`` order.

    ``target_train_states`` are freshly built train states of the current
    config. They give Orbax the tree structure and keep ``apply_fn`` and the
    optimizer transform, which are not stored.
    """
    options = oxcp.CheckpointManagerOptions(read_only=True)
    manager = oxcp.CheckpointManager(checkpoint_dir, oxcp.PyTreeCheckpointer(), options)
    try:
        step = parse_optional_int(checkpoint_step)
        if step is None or step < 0:
            step = manager.latest_step()
            if step is None:
                raise FileNotFoundError(f"No checkpoint steps found in {checkpoint_dir}")
        elif step not in manager.all_steps():
            raise FileNotFoundError(
                f"Step {step} not found in {checkpoint_dir}; available: {sorted(manager.all_steps())}"
            )

        reverse = _on_disk_order_is_reversed(manager, step, target_train_states)
        ordered = list(reversed(target_train_states)) if reverse else list(target_train_states)
        target = {
            "model": ordered,
            "metrics": _metrics_restore_template(manager, step, len(ordered)),
        }
        try:
            restored = manager.restore(
                step,
                items=target,
                restore_kwargs={"restore_args": orbax_utils.restore_args_from_target(target)},
            )
        except TypeError:
            restored = manager.restore(step, args=oxcp.args.PyTreeRestore(target))
    finally:
        manager.close()

    if not isinstance(restored, dict) or "model" not in restored:
        raise RuntimeError("Checkpoint restore did not return a {'model': train_states} tree.")
    train_states = list(restored["model"])
    if reverse:
        train_states.reverse()
    print(
        f"[restore] loaded step {step} from {checkpoint_dir} "
        f"(on-disk order: {'reversed' if reverse else 'instance order'})"
    )
    return train_states, int(step)


def apply_restore(
    mode: str,
    fresh_train_states: Sequence[Any],
    restored_train_states: Sequence[Any],
    restored_step: int,
) -> Tuple[List[Any], int]:
    """Combine fresh and restored train states according to the restore mode.

    Returns the train states to train with and the number of updates that
    are already done (0 for a warm start).
    """
    mode = resolve_restore_mode(mode)
    if len(fresh_train_states) != len(restored_train_states):
        raise ValueError(
            f"Expected {len(fresh_train_states)} train states, checkpoint has {len(restored_train_states)}"
        )
    if mode == "weights":
        merged = [
            fresh.replace(params=restored.params)
            for fresh, restored in zip(fresh_train_states, restored_train_states)
        ]
        return merged, 0
    return list(restored_train_states), int(restored_step)


def restore_for_training(
    config: Dict[str, Any],
    fresh_train_states: Sequence[Any],
    signature: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Any], int]:
    """Entry point for the training script. No restore key set: nothing changes.

    With ``signature`` given, a ``full`` restore is checked against the
    settings stored by the run that wrote the checkpoint.
    """
    checkpoint_dir = config.get("RESTORE_CHECKPOINT_DIR")
    if _is_blank(checkpoint_dir):
        return list(fresh_train_states), 0
    mode = resolve_restore_mode(config.get("RESTORE_MODE"))
    if mode == "full" and signature is not None:
        check_run_signature(
            str(checkpoint_dir), signature, config.get("RESTORE_ALLOW_UNVERIFIED", False)
        )
    restored, step = restore_train_states(
        str(checkpoint_dir), config.get("RESTORE_STEP"), fresh_train_states
    )
    train_states, start_update = apply_restore(mode, fresh_train_states, restored, step)
    print(f"[restore] mode={mode}, continuing after update {start_update}")
    return train_states, start_update
