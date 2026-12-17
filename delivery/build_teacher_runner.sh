#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
docker info >/dev/null 2>&1 || { echo "Docker Engine is unavailable" >&2; exit 2; }
if ! docker image inspect online-inekf-lstm:dev >/dev/null 2>&1; then
  bash "$root/online/setup_lstm_environment.sh"
fi
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev bash -c '
  cmake -S ekf_inekf_sbg_pipeline -B ekf_inekf_sbg_pipeline/build -DCMAKE_BUILD_TYPE=Release
  cmake --build ekf_inekf_sbg_pipeline/build -j"$(nproc)"
'
