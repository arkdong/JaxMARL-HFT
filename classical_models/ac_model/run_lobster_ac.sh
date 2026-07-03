#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_ROOT}"

RISK_AVERSION_GRID="${RISK_AVERSION_GRID:-0,0.25,0.5,1}"
TEST_RISK_AVERSION_GRID="${TEST_RISK_AVERSION_GRID:-0,0.25,0.5,1}"

PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"

PYTHONPATH="${REPO_ROOT}/classical_models/ac_model/src${PYTHONPATH:+:${PYTHONPATH}}" \
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/jaxmarl_hft_matplotlib}" \
"${PYTHON_BIN}" -m ac_benchmark.cli run-lobster \
  --data-format lobster \
  --data-dir data/rawLOBSTER/AMZN \
  --cache-dir none \
  --output-dir results/AC \
  --lobster-levels 10 \
  --risk-aversion-grid "${RISK_AVERSION_GRID}" \
  --test-risk-aversion-grid "${TEST_RISK_AVERSION_GRID}"
