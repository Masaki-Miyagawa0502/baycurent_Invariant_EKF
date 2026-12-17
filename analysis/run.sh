#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: bash analysis/run.sh PACKAGE_RELATIVE_SBG_RECORDS_JSON [PACKAGE_RELATIVE_OUTPUT_DIR] [MOTION_PARAMETERS_JSON]" >&2
  exit 2
fi
input="$1"
output="${2:-outputs/$(TZ=Asia/Tokyo date +%Y-%m-%d_%H-%M-%S)_motion}"
parameters="${3:-config/motion_parameters.json}"
[[ -f "$root/$input" ]] || { echo "Input JSON not found: $input" >&2; exit 2; }
[[ -f "$root/$parameters" ]] || { echo "Motion parameters not found: $parameters" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "Docker Engine is unavailable" >&2; exit 2; }
if ! docker image inspect online-inekf-lstm:dev >/dev/null 2>&1; then
  bash "$root/online/setup_lstm_environment.sh"
fi
if ! docker image inspect delivery-motion:1 >/dev/null 2>&1; then
  docker build -t delivery-motion:1 -f "$root/analysis/Dockerfile" "$root/analysis"
fi
docker run --rm -v "$root:/workspace" -w /workspace delivery-motion:1 \
  python3 analysis/run_motion.py "$input" --output-dir "$output" --parameters "$parameters"

echo "Results folder: $output"
