#!/usr/bin/env bash
set -euo pipefail
# PyTorch and XGBoost ship separate OpenMP runtimes on macOS; one thread avoids their clash.
[ "$(uname)" = "Darwin" ] && export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"

python_bin="${PYTHON:-python}"
exec "$python_bin" scripts/run_all_method_demos.py "$@"
