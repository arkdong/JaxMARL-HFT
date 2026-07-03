#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLASSICAL_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CLASSICAL_ROOT}/.." && pwd)"

cd "${REPO_ROOT}"

if command -v uv >/dev/null 2>&1; then
  RUNNER=(uv run --project "${CLASSICAL_ROOT}" python "${SCRIPT_DIR}/script/run_as_baseline.py")
else
  RUNNER=(python "${SCRIPT_DIR}/script/run_as_baseline.py")
fi

"${RUNNER[@]}" \
  --data-format lobster \
  --data-dir "${REPO_ROOT}/data/rawLOBSTER/AMZN" \
  --cache-dir "${REPO_ROOT}/data/cache/as_lobster_10" \
  --as-horizon-mode finite_episode \
  --risk-aversion-values 0,0.25,0.5,1 \
  --include-symmetric \
  "$@"
