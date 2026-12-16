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
    ``NUM_UPDATES // 2``, the behaviour before this change.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import numpy as np
import orbax.checkpoint as oxcp
from flax.training import orbax_utils

RESTORE_MODES = ("full", "weights")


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
    config: Dict[str, Any], fresh_train_states: Sequence[Any]
) -> Tuple[List[Any], int]:
    """Entry point for the training script. No restore key set: nothing changes."""
    checkpoint_dir = config.get("RESTORE_CHECKPOINT_DIR")
    if checkpoint_dir is None or str(checkpoint_dir).strip().lower() in {"", "none", "null"}:
        return list(fresh_train_states), 0
    mode = resolve_restore_mode(config.get("RESTORE_MODE"))
    restored, step = restore_train_states(
        str(checkpoint_dir), config.get("RESTORE_STEP"), fresh_train_states
    )
    train_states, start_update = apply_restore(mode, fresh_train_states, restored, step)
    print(f"[restore] mode={mode}, continuing after update {start_update}")
    return train_states, start_update
