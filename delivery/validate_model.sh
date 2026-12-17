#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: bash delivery/validate_model.sh PACKAGE_RELATIVE_DATASET_JSON [train|valid|test|all] [PACKAGE_RELATIVE_OUTPUT_CSV]" >&2
  exit 2
fi
dataset="$1"
split="${2:-all}"
output="${3:-delivery/outputs/$(TZ=Asia/Tokyo date +%Y-%m-%d_%H-%M-%S)_validation/validation.csv}"
[[ -f "$root/$dataset" ]] || { echo "Dataset not found: $dataset" >&2; exit 2; }
[[ "$split" == train || "$split" == valid || "$split" == test || "$split" == all ]] || {
  echo "Invalid split: $split" >&2; exit 2;
}
[[ "$output" != /* && "$output" != *..* ]] || { echo "Output must be package-relative" >&2; exit 2; }
[[ ! -e "$root/$output" ]] || { echo "Output already exists: $output" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "Docker Engine is unavailable" >&2; exit 2; }
if ! docker image inspect online-inekf-lstm:dev >/dev/null 2>&1; then
  bash "$root/online/setup_lstm_environment.sh"
fi
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 delivery/validate_model.py --dataset "$dataset" --split "$split" --output "$output"

echo "Results folder: $(dirname "$output")"
