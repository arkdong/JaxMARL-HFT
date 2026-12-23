"""Settings of the Snellius job scripts that the stop-quoting study's last runs use.

The block between the two marker comments is cut out of the job script and run
in bash, so the test exercises the text that runs on the cluster.
"""
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SBATCH = REPO / "snellius_scripts" / "jobs" / "run_train.sbatch"
ENV_FILE = REPO / "snellius_scripts" / "experiments" / "stop_quoting_short.env"


def _block() -> str:
    text = SBATCH.read_text()
    start = text.index("# >>> extra overrides")
    end = text.index("# <<< extra overrides")
    assert start < end
    return text[start:end]


def _run(extra, existing=("++SEED=42", "++AGENT_CONFIGS.MarketMaking.rho_mm=0.0")):
    script = (
        "set -euo pipefail\n"
        "HYDRA_OVERRIDES=(" + " ".join(f"'{item}'" for item in existing) + ")\n"
        + _block()
        + "\nprintf '%s\\n' \"${HYDRA_OVERRIDES[@]}\"\n"
    )
    env = {"PATH": "/usr/bin:/bin"}
    if extra is not None:
        env["EXTRA_HYDRA_OVERRIDES"] = extra
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, cwd="/")


def test_block_comes_after_every_other_override_and_before_the_run():
    text = SBATCH.read_text()
    assert text.index("++RESTORE_MODE") < text.index("# >>> extra overrides")
    assert text.index("# <<< extra overrides") < text.index("srun ")


def test_unset_or_empty_changes_nothing():
    for extra in (None, ""):
        done = _run(extra)
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == ["++SEED=42", "++AGENT_CONFIGS.MarketMaking.rho_mm=0.0"]


def test_entries_are_appended_in_order_and_lists_stay_whole():
    done = _run("++ENT_COEF=[0.05,0.01]   ++VF_COEF=[0.5,0.5]")
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[2:4] == ["++ENT_COEF=[0.05,0.01]", "++VF_COEF=[0.5,0.5]"]


def test_brackets_are_not_expanded_as_file_patterns(tmp_path):
    # A file named like a match of the pattern must not replace the override.
    (tmp_path / "++ENT_COEF=0").write_text("")
    script = (
        "set -euo pipefail\nHYDRA_OVERRIDES=('++SEED=42')\n" + _block()
        + "\nprintf '%s\\n' \"${HYDRA_OVERRIDES[@]}\"\n"
    )
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "EXTRA_HYDRA_OVERRIDES": "++ENT_COEF=[0.05,0.01]"},
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["++SEED=42", "++ENT_COEF=[0.05,0.01]"]


def test_a_key_the_script_already_sets_is_refused():
    for extra in ("++SEED=7", "++ENT_COEF=[0.05,0.01] ++AGENT_CONFIGS.MarketMaking.rho_mm=1.0"):
        done = _run(extra)
        assert done.returncode == 2, (extra, done.stdout)
        assert "already sets" in done.stderr


def test_an_entry_of_another_form_is_refused():
    for extra in ("ENT_COEF=[0.05,0.01]", "+ENT_COEF=0.05", "++ENT_COEF", "++=3", "--config-name=other"):
        done = _run(extra)
        assert done.returncode == 2, (extra, done.stdout)
        assert "not of the form" in done.stderr


def _env_values(overrides):
    names = ["PARTITION", "CPUS_PER_TASK", "MEM", "EXTRA_HYDRA_OVERRIDES", "CONFIG_NAME", "WALLTIME"]
    script = f"source '{ENV_FILE}'\n" + "\n".join(f'echo "{n}=${{{n}}}"' for n in names)
    env = {"PATH": "/usr/bin:/bin", "SEED": "42", "RHO_MM": "0.0", "RHO_MULT_LABEL": "0", **overrides}
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return dict(line.split("=", 1) for line in done.stdout.splitlines())


def test_experiment_file_defaults_are_the_protocols():
    values = _env_values({})
    assert values["PARTITION"] == "gpu_h100" and values["CPUS_PER_TASK"] == "16" and values["MEM"] == "180G"
    assert values["EXTRA_HYDRA_OVERRIDES"] == "" and values["WALLTIME"] == "04:30:00"
    assert values["CONFIG_NAME"] == "ippo_rnn_JAXMARL_mm_risk_sweep"


def test_experiment_file_takes_resources_and_extra_overrides_from_the_caller():
    values = _env_values({
        "PARTITION": "gpu_a100", "CPUS_PER_TASK": "18", "MEM": "100G",
        "EXTRA_HYDRA_OVERRIDES": "++ENT_COEF=[0.05,0.01]",
    })
    assert values["PARTITION"] == "gpu_a100" and values["CPUS_PER_TASK"] == "18" and values["MEM"] == "100G"
    assert values["EXTRA_HYDRA_OVERRIDES"] == "++ENT_COEF=[0.05,0.01]"


def test_hydra_reads_the_entropy_override_as_a_list_per_agent_type():
    pytest = __import__("pytest")
    pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(REPO / "config" / "rl_configs"), version_base="1.3"):
        plain = compose(config_name="ippo_rnn_JAXMARL_mm_risk_sweep")
        changed = compose(
            config_name="ippo_rnn_JAXMARL_mm_risk_sweep", overrides=["++ENT_COEF=[0.05,0.01]"]
        )
    assert list(plain["ENT_COEF"]) == [0.01, 0.01]
    assert list(changed["ENT_COEF"]) == [0.05, 0.01]
    # nothing else moves
    rest = lambda cfg: {k: v for k, v in cfg.items() if k != "ENT_COEF"}
    assert rest(plain) == rest(changed)


EVAL_ENV_FILE = REPO / "snellius_scripts" / "eval" / "stop_quoting_test.env"


def _eval_env_values(overrides):
    names = ["EXP_NAME", "JOB_NAME", "PARTITION", "CPUS_PER_TASK", "MEM", "WALLTIME", "DETERMINISTIC_EVAL"]
    script = f"source '{EVAL_ENV_FILE}'\n" + "\n".join(f'echo "{n}=${{{n}}}"' for n in names)
    done = subprocess.run(
        ["bash", "-c", script], env={"PATH": "/usr/bin:/bin", **overrides}, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return dict(line.split("=", 1) for line in done.stdout.splitlines())


def test_evaluation_file_defaults_are_unchanged():
    values = _eval_env_values({"BATCH_SEEDS": "42"})
    assert values == {
        "EXP_NAME": "stop_quoting_test_seed42", "JOB_NAME": "sq-eval-test-s42", "PARTITION": "gpu_h100",
        "CPUS_PER_TASK": "16", "MEM": "180G", "WALLTIME": "03:00:00", "DETERMINISTIC_EVAL": "False",
    }
    values = _eval_env_values({})
    assert values["EXP_NAME"] == "stop_quoting_test" and values["JOB_NAME"] == "sq-eval-test"


def test_evaluation_file_takes_names_and_resources_from_the_caller():
    values = _eval_env_values({
        "BATCH_SEEDS": "45", "JOB_NAME": "sq-eval-full-s45", "EXP_NAME": "stop_quoting_full_seed45",
        "PARTITION": "gpu_a100", "CPUS_PER_TASK": "18", "MEM": "120G", "WALLTIME": "00:45:00",
    })
    assert values["JOB_NAME"] == "sq-eval-full-s45" and values["EXP_NAME"] == "stop_quoting_full_seed45"
    assert values["PARTITION"] == "gpu_a100" and values["CPUS_PER_TASK"] == "18" and values["MEM"] == "120G"
    assert values["WALLTIME"] == "00:45:00"
