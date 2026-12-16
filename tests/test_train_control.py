"""Tests for the stop-early and restore helpers of the training script.

They run on CPU without market data. Two small networks of different shape
stand in for the market-making and execution agents, are trained for a few
steps, saved in the layout ``ippo_rnn_JAXMARL.py`` writes, and restored.
"""

import functools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as oxcp
import pytest
from flax.training import orbax_utils
from flax.training.train_state import TrainState

from gymnax_exchange.jaxrl.MARL import train_control as tc

NUM_UPDATES = 20
STEPS_PER_UPDATE = 4  # NUM_MINIBATCHES * UPDATE_EPOCHS in the training script
LEARNING_RATE = 1e-2


def _linear_schedule(lr, count):
    frac = 1.0 - (count // STEPS_PER_UPDATE) / NUM_UPDATES
    return lr * frac


class _Net(nn.Module):
    features: int
    outputs: int

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.features)(x))
        return nn.Dense(self.outputs)(x)


def _fresh_train_states(seed):
    """Two train states with different shapes, built like the training script."""
    states = []
    for i, (features, outputs, obs_dim) in enumerate([(8, 10, 3), (16, 4, 5)]):
        net = _Net(features, outputs)
        params = net.init(jax.random.PRNGKey(seed + i), jnp.zeros((1, obs_dim)))
        tx = optax.chain(
            optax.clip_by_global_norm(0.5),
            optax.adam(
                learning_rate=functools.partial(_linear_schedule, LEARNING_RATE), eps=1e-5
            ),
        )
        states.append(TrainState.create(apply_fn=net.apply, params=params, tx=tx))
    return states


def _train(states, n_updates, seed=0):
    """Deterministic gradient steps, n_updates * STEPS_PER_UPDATE per network."""
    out = []
    for i, state in enumerate(states):
        obs_dim = [3, 5][i]
        x = jax.random.normal(jax.random.PRNGKey(100 + seed + i), (32, obs_dim))

        def loss_fn(params, state=state, x=x):
            return jnp.mean((state.apply_fn(params, x) - 1.0) ** 2)

        for _ in range(n_updates * STEPS_PER_UPDATE):
            state = state.apply_gradients(grads=jax.grad(loss_fn)(state.params))
        out.append(state)
    return out


def _save(directory, step, states, with_eval=False):
    """Save in the layout of ippo_rnn_JAXMARL.py."""
    metrics = {"train_rewards": [jnp.float32(0.1), jnp.float32(0.2)]}
    if with_eval:
        metrics["eval_rewards"] = [jnp.float32(0.3), jnp.float32(0.4)]
    ckpt = {"model": states, "metrics": metrics}
    manager = oxcp.CheckpointManager(
        str(directory),
        oxcp.PyTreeCheckpointer(),
        oxcp.CheckpointManagerOptions(max_to_keep=2, create=True),
    )
    manager.save(step, ckpt, save_kwargs={"save_args": orbax_utils.save_args_from_target(ckpt)})
    manager.wait_until_finished()
    manager.close()


def _leaves(tree):
    return [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(tree)]


def _assert_trees_equal(a, b):
    leaves_a, leaves_b = _leaves(a), _leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b):
        np.testing.assert_array_equal(x, y)


def _adam_count(state):
    return int(np.asarray(state.opt_state[1][0].count))


# --- small parsers ---------------------------------------------------------


@pytest.mark.parametrize(
    "stop_after, expected",
    [(None, 1907), ("", 1907), ("null", 1907), (250, 250), ("250", 250), (5000, 1907)],
)
def test_resolve_final_update(stop_after, expected):
    assert tc.resolve_final_update(1907, stop_after) == expected


@pytest.mark.parametrize("bad", [0, -3, "0"])
def test_resolve_final_update_rejects_non_positive(bad):
    with pytest.raises(ValueError):
        tc.resolve_final_update(1907, bad)


def test_resolve_keep_period_defaults_to_half_of_the_schedule():
    assert tc.resolve_keep_period(1907, None) == 953
    assert tc.resolve_keep_period(1907, 250) == 250
    assert tc.resolve_keep_period(1, None) is None


def test_resolve_restore_mode():
    assert tc.resolve_restore_mode(None) == "full"
    assert tc.resolve_restore_mode("Weights") == "weights"
    with pytest.raises(ValueError):
        tc.resolve_restore_mode("params")


def test_no_restore_key_changes_nothing():
    fresh = _fresh_train_states(0)
    for config in ({}, {"RESTORE_CHECKPOINT_DIR": None}, {"RESTORE_CHECKPOINT_DIR": ""}):
        states, start = tc.restore_for_training(config, fresh)
        assert start == 0
        assert all(a is b for a, b in zip(states, fresh))


# --- restore ---------------------------------------------------------------


def test_full_restore_returns_the_saved_state_exactly(tmp_path):
    trained = _train(_fresh_train_states(0), n_updates=4)
    _save(tmp_path, 4, trained)

    target = _fresh_train_states(7)  # a different initialisation
    config = {"RESTORE_CHECKPOINT_DIR": str(tmp_path), "RESTORE_MODE": "full"}
    states, start = tc.restore_for_training(config, target)

    assert start == 4
    for restored, saved in zip(states, trained):
        _assert_trees_equal(restored.params, saved.params)
        _assert_trees_equal(restored.opt_state, saved.opt_state)
        assert int(np.asarray(restored.step)) == int(np.asarray(saved.step)) == 16
        assert _adam_count(restored) == 16


def test_continuing_after_a_full_restore_matches_an_uninterrupted_run(tmp_path):
    """Four updates, save, load, two more updates == six updates in one go.

    This covers parameters, Adam moments and the learning-rate schedule. The
    environment state is not part of a checkpoint and is not tested here.
    """
    six_in_one_go = _train(_fresh_train_states(0), n_updates=6)

    four = _train(_fresh_train_states(0), n_updates=4)
    _save(tmp_path, 4, four)
    states, start = tc.restore_for_training(
        {"RESTORE_CHECKPOINT_DIR": str(tmp_path)}, _fresh_train_states(7)
    )
    continued = _train(states, n_updates=2)

    assert start == 4
    for a, b in zip(continued, six_in_one_go):
        for x, y in zip(_leaves(a.params), _leaves(b.params)):
            np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)
        assert _adam_count(a) == _adam_count(b) == 24


def test_weights_restore_takes_parameters_only(tmp_path):
    trained = _train(_fresh_train_states(0), n_updates=4)
    _save(tmp_path, 4, trained)

    target = _fresh_train_states(7)
    config = {"RESTORE_CHECKPOINT_DIR": str(tmp_path), "RESTORE_MODE": "weights"}
    states, start = tc.restore_for_training(config, target)

    assert start == 0
    for restored, saved, fresh in zip(states, trained, target):
        _assert_trees_equal(restored.params, saved.params)
        _assert_trees_equal(restored.opt_state, fresh.opt_state)
        assert int(np.asarray(restored.step)) == 0
        assert _adam_count(restored) == 0


def test_restore_handles_reversed_on_disk_order(tmp_path):
    """Thesis-mm-risk checkpoints store the two agents in reversed order."""
    trained = _train(_fresh_train_states(0), n_updates=2)
    _save(tmp_path, 2, list(reversed(trained)))

    states, start = tc.restore_for_training(
        {"RESTORE_CHECKPOINT_DIR": str(tmp_path)}, _fresh_train_states(7)
    )
    assert start == 2
    for restored, saved in zip(states, trained):
        _assert_trees_equal(restored.params, saved.params)


def test_restore_reads_checkpoints_that_also_store_eval_rewards(tmp_path):
    trained = _train(_fresh_train_states(0), n_updates=1)
    _save(tmp_path, 1, trained, with_eval=True)
    states, start = tc.restore_for_training(
        {"RESTORE_CHECKPOINT_DIR": str(tmp_path)}, _fresh_train_states(7)
    )
    assert start == 1
    _assert_trees_equal(states[0].params, trained[0].params)


def test_restore_step_selects_a_checkpoint(tmp_path):
    two = _train(_fresh_train_states(0), n_updates=2)
    _save(tmp_path, 2, two)
    three = _train(two, n_updates=1)
    _save(tmp_path, 3, three)

    latest, start_latest = tc.restore_for_training(
        {"RESTORE_CHECKPOINT_DIR": str(tmp_path), "RESTORE_STEP": "latest"},
        _fresh_train_states(7),
    )
    chosen, start_chosen = tc.restore_for_training(
        {"RESTORE_CHECKPOINT_DIR": str(tmp_path), "RESTORE_STEP": 2},
        _fresh_train_states(7),
    )
    assert (start_latest, start_chosen) == (3, 2)
    _assert_trees_equal(latest[0].params, three[0].params)
    _assert_trees_equal(chosen[0].params, two[0].params)


def test_restore_fails_loudly_on_missing_step_and_wrong_shapes(tmp_path):
    trained = _train(_fresh_train_states(0), n_updates=1)
    _save(tmp_path, 1, trained)

    with pytest.raises(FileNotFoundError):
        tc.restore_for_training(
            {"RESTORE_CHECKPOINT_DIR": str(tmp_path), "RESTORE_STEP": 99},
            _fresh_train_states(7),
        )

    wrong = _fresh_train_states(7)
    wrong[0] = wrong[1]  # both targets now have the shape of the second network
    with pytest.raises(ValueError):
        tc.restore_for_training({"RESTORE_CHECKPOINT_DIR": str(tmp_path)}, wrong)


def test_restore_does_not_delete_or_write_in_the_source_directory(tmp_path):
    states = _fresh_train_states(0)
    for step in (1, 2):
        states = _train(states, n_updates=1)
        _save(tmp_path, step, states)
    before = sorted(p.name for p in tmp_path.iterdir())
    tc.restore_for_training({"RESTORE_CHECKPOINT_DIR": str(tmp_path)}, _fresh_train_states(7))
    assert sorted(p.name for p in tmp_path.iterdir()) == before
