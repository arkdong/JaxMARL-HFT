from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def test_generate_ac_thesis_plots_tiny_fixture(tmp_path: Path) -> None:
    input_dir = tmp_path / "inputs"
    out_dir = tmp_path / "plots"
    input_dir.mkdir()

    risks = [0.0, 0.25, 0.5, 1.0]
    kappas = [0.0, 2.0, 4.0, 8.0]
    summary_rows = []
    metric_rows = []
    for order, (risk, kappa) in enumerate(zip(risks, kappas)):
        summary_rows.append(
            {
                "risk_aversion": risk,
                "risk_aversion_label": f"risk{str(risk).replace('.', 'p').rstrip('0').rstrip('p')}",
                "risk_to_kappa_multiplier": 8.0,
                "kappa_T": kappa,
                "n_episodes": 3,
                "slippage_ticks_per_share_mean": 1.0 + order,
                "slippage_ticks_per_share_ci95_lo": 0.8 + order,
                "slippage_ticks_per_share_ci95_hi": 1.2 + order,
                "avg_sq_remaining_mean": 100.0 - 12.0 * order,
            }
        )
        for ep in range(3):
            metric_rows.append(
                {
                    "episode_id": f"2026-04-08_{ep:04d}",
                    "episode_key": f"2026-04-08_{ep:04d}",
                    "risk_aversion": risk,
                    "risk_aversion_label": summary_rows[-1]["risk_aversion_label"],
                    "risk_to_kappa_multiplier": 8.0,
                    "kappa_T": kappa,
                    "task_size": 600,
                    "n_steps": 64,
                    "lot_size": 10,
                    "slippage_ticks_per_share": 1.0 + order + 0.1 * ep,
                }
            )

    plan = pd.DataFrame(
        {
            "episode_id": [f"2026-04-08_{ep:04d}" for ep in range(3)],
            "direction": ["buy", "sell", "buy"],
        }
    )
    pd.DataFrame(summary_rows).to_csv(input_dir / "policy_summary.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(input_dir / "episode_metrics.csv", index=False)
    plan.to_csv(input_dir / "episode_plan.csv", index=False)

    script = Path("classical_models/ac_model/scripts/generate_ac_thesis_plots.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--input-dir",
            str(input_dir),
            "--out-dir",
            str(out_dir),
            "--formats",
            "png",
            "--n-boot",
            "0",
        ],
        check=True,
    )

    expected = [
        "01_ac_risk_cost_frontier.png",
        "02_ac_remaining_trajectory.png",
        "03_ac_paired_delta_slippage.png",
        "04_ac_slippage_distribution.png",
        "05_ac_episode_qc.png",
        "ac_risk_summary.csv",
        "ac_paired_delta_slippage.csv",
        "plot_manifest.json",
    ]
    for name in expected:
        assert (out_dir / name).exists()

    manifest = json.loads((out_dir / "plot_manifest.json").read_text())
    assert manifest["risk_aversion_grid"] == risks
    assert manifest["derived_kappa_T_grid"] == kappas
