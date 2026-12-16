"""Tests for the run discovery and the summary of eval_stop_quoting_runs.py.

They need neither JAX nor a GPU: the evaluator itself is not started.
"""

import csv
import json
import math

import pytest

from gymnax_exchange.jaxrl.MARL import eval_stop_quoting_runs as sq

RHO_STAR = 0.027763873217931306


def _make_run(project_dir, name, steps, signature=None):
    run_dir = project_dir / name
    run_dir.mkdir(parents=True)
    for step in steps:
        (run_dir / str(step)).mkdir()
    if signature is not None:
        (run_dir / "run_signature.json").write_text(json.dumps(signature))
    return run_dir


# ---------------------------------------------------------------- run names


@pytest.mark.parametrize(
    "name, label, multiple, seed",
    [
        ("sq_rho0_seed42", "0", 0.0, 42),
        ("sq_rho0p25_seed44", "0p25", 0.25, 44),
        ("sq_rho0p75_seed48", "0p75", 0.75, 48),
        ("sq_rho1_seed45", "1", 1.0, 45),
        ("sq_rho1p5_seed47", "1p5", 1.5, 47),
    ],
)
def test_parse_run_name(name, label, multiple, seed):
    parsed = sq.parse_run_name(name)
    assert parsed["restore_run"] == name
    assert parsed["rho_label"] == label
    assert parsed["rho_multiple"] == multiple
    assert parsed["seed"] == seed
    assert parsed["rho_mm"] == pytest.approx(multiple * RHO_STAR, rel=1e-12)


@pytest.mark.parametrize(
    "name",
    ["rho0p5", "combo_mm0p5_ex0", "sq_rho0p5", "sq_rho_seed42", "sq_rho0p5_seed", "sq_rho0.5_seed42",
     "sq_rho0p5_seed42_old", "check_sq_rho0p5_seed42"],
)
def test_parse_run_name_rejects_other_folders(name):
    assert sq.parse_run_name(name) is None


def test_rho_star_is_the_thesis_value():
    assert sq.RHO_MM_STAR == RHO_STAR


def test_parse_int_list():
    assert sq.parse_int_list("250,500") == [250, 500]
    assert sq.parse_int_list(" 250 , 500 ,") == [250, 500]
    assert sq.parse_int_list([250, "500"]) == [250, 500]
    assert sq.parse_int_list(42) == [42]
    assert sq.parse_int_list("") == []
    assert sq.parse_int_list(None) == []


# ---------------------------------------------------------------- discovery


def test_discover_finds_every_run_and_step_in_seed_then_penalty_order(tmp_path):
    project = tmp_path / "StopQuoting-jaxmarl"
    for name in ["sq_rho1_seed44", "sq_rho0_seed44", "sq_rho0p5_seed42", "sq_rho0_seed42"]:
        _make_run(project, name, [250, 499, 500])
    found, missing = sq.discover_checkpoints(project, [250, 500])
    assert missing == []
    assert [(r["restore_run"], r["checkpoint_step"]) for r in found] == [
        ("sq_rho0_seed42", 250), ("sq_rho0_seed42", 500),
        ("sq_rho0p5_seed42", 250), ("sq_rho0p5_seed42", 500),
        ("sq_rho0_seed44", 250), ("sq_rho0_seed44", 500),
        ("sq_rho1_seed44", 250), ("sq_rho1_seed44", 500),
    ]
    first = found[2]
    assert first["restore_project"] == "StopQuoting-jaxmarl"
    assert first["inv_penalty"] == "quadratic_rho"
    assert first["rho_mm"] == pytest.approx(0.5 * RHO_STAR)
    assert first["checkpoint_dir"] == str(project / "sq_rho0p5_seed42")


def test_discover_reports_missing_steps_and_ignores_other_folders(tmp_path, capsys):
    project = tmp_path / "proj"
    _make_run(project, "sq_rho0_seed42", [250, 500])
    _make_run(project, "sq_rho1_seed42", [250])          # timed out before 500
    _make_run(project, "rho0p5", [1898])                  # a thesis-style folder
    (project / "notes.txt").write_text("not a run")
    found, missing = sq.discover_checkpoints(project, [250, 500])
    assert [(r["restore_run"], r["checkpoint_step"]) for r in found] == [
        ("sq_rho0_seed42", 250), ("sq_rho0_seed42", 500), ("sq_rho1_seed42", 250),
    ]
    assert [(r["restore_run"], r["checkpoint_step"]) for r in missing] == [("sq_rho1_seed42", 500)]
    assert "rho0p5" in capsys.readouterr().out


def test_discover_filters_by_seed_and_by_name(tmp_path):
    project = tmp_path / "proj"
    for name in ["sq_rho0_seed42", "sq_rho1_seed42", "sq_rho0_seed44", "sq_rho1_seed44"]:
        _make_run(project, name, [250])
    found, _ = sq.discover_checkpoints(project, [250], only_seeds=[44])
    assert [r["restore_run"] for r in found] == ["sq_rho0_seed44", "sq_rho1_seed44"]
    found, _ = sq.discover_checkpoints(project, [250], only_runs=["sq_rho1_seed42"])
    assert [r["restore_run"] for r in found] == ["sq_rho1_seed42"]
    with pytest.raises(FileNotFoundError):
        sq.discover_checkpoints(project, [250], only_runs=["sq_rho2_seed42"])


def test_discover_needs_a_project_folder_and_steps(tmp_path):
    with pytest.raises(FileNotFoundError):
        sq.discover_checkpoints(tmp_path / "absent", [250])
    (tmp_path / "proj").mkdir()
    with pytest.raises(ValueError):
        sq.discover_checkpoints(tmp_path / "proj", [])


# ------------------------------------------------- coefficient and signature


def test_rho_comes_from_the_run_signature(tmp_path):
    project = tmp_path / "proj"
    # The value the launcher passed, as train_control.run_signature stores it.
    stored = 0.013881936608965653
    _make_run(project, "sq_rho0p5_seed44", [250],
              signature={"SEED": 44, "MarketMaking.rho_mm": stored, "Execution.rho_ex": 0.0})
    found, _ = sq.discover_checkpoints(project, [250])
    assert found[0]["rho_mm"] == stored


def test_signature_that_contradicts_the_label_is_an_error(tmp_path):
    project = tmp_path / "proj"
    _make_run(project, "sq_rho0p5_seed44", [250],
              signature={"SEED": 44, "MarketMaking.rho_mm": 0.25 * RHO_STAR})
    with pytest.raises(ValueError, match="rho_mm"):
        sq.discover_checkpoints(project, [250])


def test_thesis_rounded_coefficient_is_rejected_like_in_training(tmp_path):
    # 0.0138819366 differs from 0.5 rho* by 9e-12, inside 1e-8 rho* = 2.8e-10.
    project = tmp_path / "proj"
    _make_run(project, "sq_rho0p5_seed42", [250],
              signature={"SEED": 42, "MarketMaking.rho_mm": 0.0138819366})
    found, _ = sq.discover_checkpoints(project, [250])
    assert found[0]["rho_mm"] == 0.0138819366
    # 0.01388 is off by 1.9e-6 and must not pass.
    project2 = tmp_path / "proj2"
    _make_run(project2, "sq_rho0p5_seed42", [250],
              signature={"SEED": 42, "MarketMaking.rho_mm": 0.01388})
    with pytest.raises(ValueError):
        sq.discover_checkpoints(project2, [250])


def test_signature_with_another_seed_is_an_error(tmp_path):
    project = tmp_path / "proj"
    _make_run(project, "sq_rho0_seed44", [250], signature={"SEED": 42, "MarketMaking.rho_mm": 0.0})
    with pytest.raises(ValueError, match="seed"):
        sq.discover_checkpoints(project, [250])


def test_run_without_signature_uses_the_label(tmp_path):
    project = tmp_path / "proj"
    _make_run(project, "sq_rho1p5_seed42", [250])
    found, _ = sq.discover_checkpoints(project, [250])
    assert found[0]["rho_mm"] == pytest.approx(1.5 * RHO_STAR, rel=1e-12)


# ------------------------------------------------------------------ summary


def _episode(buy, sell, reward=0.0, **extra):
    row = {"combo": "LL", "sum_buyQuant": str(buy), "sum_sellQuant": str(sell),
           "mm_sum_reward": str(reward)}
    row.update({key: str(value) for key, value in extra.items()})
    return row


def test_summary_of_a_policy_that_never_trades():
    rows = [_episode(0, 0, 0.0, no_trade_rate_mm=1.0) for _ in range(4)]
    summary = sq.summarise_episode_rows(rows)
    assert summary["n_episodes"] == 4
    assert summary["mean_traded_volume"] == 0.0
    assert summary["share_episodes_without_trade"] == 1.0
    assert summary["mean_no_quote_rate"] == 1.0
    assert summary["mean_reward_mm"] == 0.0


def test_summary_means_and_standard_deviations():
    rows = [
        _episode(10, 20, 1.0, sum_reward_base_mm=2.0, sum_risk_penalty_mm=1.0),
        _episode(0, 0, 3.0, sum_reward_base_mm=4.0, sum_risk_penalty_mm=1.0),
        _episode(30, 0, 5.0, sum_reward_base_mm=6.0, sum_risk_penalty_mm=1.0),
    ]
    summary = sq.summarise_episode_rows(rows)
    assert summary["mean_traded_volume"] == pytest.approx(20.0)
    assert summary["std_traded_volume"] == pytest.approx(math.sqrt(300.0))
    assert summary["share_episodes_without_trade"] == pytest.approx(1 / 3)
    assert summary["mean_buy_volume"] == pytest.approx(40 / 3)
    assert summary["mean_sell_volume"] == pytest.approx(20 / 3)
    assert summary["mean_reward_mm"] == pytest.approx(3.0)
    assert summary["std_reward_mm"] == pytest.approx(2.0)
    assert summary["mean_base_reward_mm"] == pytest.approx(4.0)
    assert summary["mean_risk_penalty_mm"] == pytest.approx(1.0)


def test_summary_leaves_out_empty_and_non_finite_cells():
    rows = [
        _episode(10, 10, 2.0, mm_final_total_pnl=""),
        _episode(30, 30, "nan", mm_final_total_pnl=8.0),
        {"combo": "LL", "sum_buyQuant": "", "sum_sellQuant": "5", "mm_sum_reward": "4.0"},
    ]
    summary = sq.summarise_episode_rows(rows)
    assert summary["n_episodes"] == 3
    assert summary["mean_traded_volume"] == pytest.approx(40.0)   # third row has no buy volume
    assert summary["mean_reward_mm"] == pytest.approx(3.0)
    assert summary["mean_final_total_pnl"] == pytest.approx(8.0)
    assert summary["mean_abs_inventory"] == ""                    # column absent everywhere


def test_summary_rows_split_by_combo_and_write_csv(tmp_path):
    run = {"restore_project": "p", "restore_run": "sq_rho0p5_seed42", "rho_label": "0p5",
           "rho_multiple": 0.5, "rho_mm": 0.5 * RHO_STAR, "seed": 42, "checkpoint_step": 250}
    rows = [_episode(10, 10), _episode(30, 30)]
    rows += [dict(_episode(100, 100), combo="BB")]
    lines = sq.summary_rows(rows, run, "test")
    by_combo = {line["combo"]: line for line in lines}
    assert set(by_combo) == {"LL", "BB"}
    assert by_combo["LL"]["mean_traded_volume"] == pytest.approx(40.0)
    assert by_combo["BB"]["mean_traded_volume"] == pytest.approx(200.0)
    assert by_combo["LL"]["time_period"] == "test"

    path = sq.write_summary_csv(tmp_path / "out" / "summary.csv", lines)
    with path.open(newline="") as f:
        read = list(csv.DictReader(f))
    assert len(read) == 2
    assert list(read[0].keys()) == list(sq.SUMMARY_FIELDS)
    assert read[0]["restore_run"] == "sq_rho0p5_seed42"
    assert float(read[0]["rho_mm"]) == 0.5 * RHO_STAR
    assert read[0]["checkpoint_step"] == "250"


# ------------------------------------------------------- reuse of old output


SETTINGS = {
    "checkpoint_dir": "/ckpt/StopQuoting-jaxmarl/sq_rho0p5_seed42",
    "env_config": "config/env_configs/2_player_mm_risk_sweep_test.json",
    "time_period": "test",
    "num_envs": 4096,
    "num_steps_eval": 64,
    "deterministic_eval": False,
    "rho_mm": 0.5 * RHO_STAR,
}


def _write_single_eval_output(run_output_dir, step, combos, drop_csv=None, **changed):
    """The files eval_checkpoint_mm_risk_baseline.py leaves for one checkpoint."""
    run_output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(SETTINGS, **changed)
    combo_results = {}
    for combo in combos:
        csv_path = run_output_dir / f"mm_risk_sweep_baseline_{combo}_episodes_step_{step}.csv"
        if combo != drop_csv:
            csv_path.write_text("combo,env_index\n")
        combo_results[combo] = {"episode_csv": str(csv_path)}
    rho_mm = settings.pop("rho_mm")
    summary = dict(settings)
    summary["eval_combos"] = list(combos)
    summary["learned_agent_configs"] = {"MarketMaking": {"rho_mm": rho_mm}}
    summary["combo_results"] = combo_results
    (run_output_dir / f"mm_risk_sweep_baseline_summary_step_{step}.json").write_text(json.dumps(summary))


def test_existing_summary_is_reused_only_when_complete(tmp_path):
    out = tmp_path / "per_checkpoint" / "sq_rho0p5_seed42"
    assert sq.existing_summary(out, 250, ["BB", "LL"], SETTINGS) is None   # nothing there

    _write_single_eval_output(out, 250, ["BB", "LL"])
    assert sq.existing_summary(out, 250, ["BB", "LL"], SETTINGS) is not None
    assert sq.existing_summary(out, 250, ["BB", "LL"]) is not None
    assert sq.existing_summary(out, 500, ["BB", "LL"], SETTINGS) is None   # other step
    assert sq.existing_summary(out, 250, ["LL"], SETTINGS) is None         # other combos asked
    assert sq.existing_summary(out, 250, ["BB", "LL", "BL", "LB"], SETTINGS) is None
    # The combo order decides the random keys, so another order is another evaluation.
    assert sq.existing_summary(out, 250, ["LL", "BB"], SETTINGS) is None

    _write_single_eval_output(out, 500, ["BB", "LL"], drop_csv="LL")       # job died mid-way
    assert sq.existing_summary(out, 500, ["BB", "LL"], SETTINGS) is None


@pytest.mark.parametrize(
    "changed",
    [
        {"time_period": "val"},
        {"num_envs": 8},
        {"num_steps_eval": 32},
        {"deterministic_eval": True},
        {"env_config": "config/env_configs/2_player_mm_risk_sweep_validation.json"},
        {"checkpoint_dir": "/ckpt/StopQuoting-check/sq_rho0p5_seed42"},
        {"rho_mm": 0.25 * RHO_STAR},
    ],
)
def test_existing_summary_made_with_other_settings_is_not_reused(tmp_path, changed):
    out = tmp_path / "per_checkpoint" / "sq_rho0p5_seed42"
    _write_single_eval_output(out, 250, ["BB", "LL"], **changed)
    assert sq.existing_summary(out, 250, ["BB", "LL"], SETTINGS) is None


def test_expected_settings_come_from_config_and_run():
    config = {"ENV_CONFIG": SETTINGS["env_config"], "TimePeriod": "test", "NUM_ENVS": "4096",
              "NUM_STEPS": 64, "DETERMINISTIC_EVAL": "False"}
    run = {"checkpoint_dir": SETTINGS["checkpoint_dir"], "rho_mm": 0.5 * RHO_STAR}
    assert sq.expected_settings(config, run) == SETTINGS


def test_tagged_file_names():
    assert sq._tagged("stop_quoting_eval_summary.csv", "seed42") == "stop_quoting_eval_summary_seed42.csv"
    assert sq._tagged("stop_quoting_eval_summary.csv", "") == "stop_quoting_eval_summary.csv"
    assert sq._tagged("manifest", "seed42") == "manifest_seed42"
