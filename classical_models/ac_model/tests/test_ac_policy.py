import numpy as np

from ac_benchmark.ac_policy import ac_holdings, ac_schedule, risk_aversion_to_kappa_T, risk_label, risk_policy_grid


def test_twap_schedule_sums_and_uniform_lots():
    sched = ac_schedule(task_size=600, n_steps=64, kappa_T=0.0, lot_size=10)
    assert sched.sum() == 600
    assert len(sched) == 64
    assert np.all(sched >= 0)
    assert sched.max() <= 20


def test_front_loaded_schedule_sums_and_front_loads():
    slow = ac_schedule(task_size=600, n_steps=64, kappa_T=0.5, lot_size=10)
    fast = ac_schedule(task_size=600, n_steps=64, kappa_T=4.0, lot_size=10)
    assert slow.sum() == 600
    assert fast.sum() == 600
    assert fast[:10].sum() > slow[:10].sum()


def test_holdings_boundary_values():
    h = ac_holdings(task_size=600, n_steps=64, kappa_T=2.0)
    assert h[0] == 600
    assert h[-1] == 0
    assert np.all(np.diff(h) <= 1e-9)


def test_normalized_risk_scale_maps_to_distinct_kappas():
    risks = [0.0, 0.25, 0.5, 1.0]
    policies = risk_policy_grid(risk_aversion_grid=risks)

    assert [policy.kappa_T for policy in policies] == [0.0, 2.0, 4.0, 8.0]
    assert [policy.risk_aversion_label for policy in policies] == ["risk0", "risk0p25", "risk0p5", "risk1"]
    assert risk_label(0.25) == "risk0p25"
    assert risk_aversion_to_kappa_T(1.0) == 8.0

    schedules = [
        ac_schedule(task_size=600, n_steps=64, kappa_T=policy.kappa_T, lot_size=10)
        for policy in policies
    ]
    for schedule in schedules:
        assert schedule.sum() == 600
    assert not np.array_equal(schedules[0], schedules[1])
    assert not np.array_equal(schedules[1], schedules[2])
    assert not np.array_equal(schedules[2], schedules[3])
    assert [int(schedule[:10].sum()) for schedule in schedules] == [100, 180, 280, 430]
