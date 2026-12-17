#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -gt 3 ]]; then
  echo "Usage: bash delivery/train.sh [PACKAGE_RELATIVE_DATASET_JSON] [NEW_PACKAGE_RELATIVE_OUTPUT_DIR] [--prepare-only]" >&2
  exit 2
fi
dataset="${1:-ekf_inekf_sbg_pipeline/output/l06_final_butter2_fc30_100hz_frd_cnn64_128_variational20_lr1e4_seed7_epoch57_20261105/dataset.json}"
output="${2:-delivery/outputs/$(TZ=Asia/Tokyo date +%Y-%m-%d_%H-%M-%S)_training}"
mode="${3:-}"
[[ -f "$root/$dataset" ]] || { echo "Dataset not found: $dataset" >&2; exit 2; }
[[ "$output" != /* && "$output" != *..* ]] || { echo "Output must be package-relative" >&2; exit 2; }
[[ ! -e "$root/$output" ]] || { echo "Output already exists: $output" >&2; exit 2; }
[[ -z "$mode" || "$mode" == "--prepare-only" ]] || { echo "Unknown option: $mode" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "Docker Engine is unavailable" >&2; exit 2; }
if ! docker image inspect online-inekf-lstm:dev >/dev/null 2>&1; then
  bash "$root/online/setup_lstm_environment.sh"
fi
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 delivery/retrain.py --dataset "$dataset" --output "$output" ${mode:+"$mode"}

echo "Results folder: $output"
