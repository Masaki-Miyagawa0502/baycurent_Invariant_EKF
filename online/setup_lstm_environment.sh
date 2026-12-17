#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -gt 1 ]]; then
  echo "Usage: bash online/setup_lstm_environment.sh [REPO_RELATIVE_MODEL_DIR]" >&2
  exit 2
fi
model="${1:-delivery/model}"
[[ -f "$root/$model/manifest.json" && -f "$root/$model/weights.pt" ]] || {
  echo "Model bundle not found: $model" >&2
  exit 2
}
command -v docker >/dev/null || { echo "Docker Engine is not installed in WSL Ubuntu" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "Docker Engine is not running or is inaccessible" >&2; exit 2; }
if ! docker image inspect ekf-inekf-sbg-pipeline:latest >/dev/null 2>&1; then
  bash "$root/ekf_inekf_sbg_pipeline/scripts/docker_build.sh"
fi
docker build -t online-inekf-lstm:dev -f "$root/online/Dockerfile.lstm" "$root/online"
docker run --rm -v "$root:/workspace:ro" -w /workspace \
  online-inekf-lstm:dev python3 online/check_lstm_environment.py \
  "$model"
