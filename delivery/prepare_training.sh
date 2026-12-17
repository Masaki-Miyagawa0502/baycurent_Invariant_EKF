#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash delivery/prepare_training.sh PACKAGE_RELATIVE_SBG_JSON RUN_ID [NEW_PACKAGE_RELATIVE_OUTPUT_DIR]" >&2
  exit 2
fi
input="$1"
run_id="$2"
output="${3:-outputs/$(TZ=Asia/Tokyo date +%Y-%m-%d_%H-%M-%S)_training_data}"
[[ -f "$root/$input" ]] || { echo "Input JSON not found: $input" >&2; exit 2; }
[[ "$output" != /* && "$output" != *..* ]] || { echo "Output must be package-relative" >&2; exit 2; }
[[ ! -e "$root/$output" ]] || { echo "Output already exists: $output" >&2; exit 2; }
bash "$root/delivery/build_teacher_runner.sh"
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 delivery/prepare_training.py "$input" "$run_id" "$output" \
  --parameters config/training_data_parameters.json

echo "Results folder: $output"
