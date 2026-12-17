#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: bash ceemd/run.sh PACKAGE_RELATIVE_SBG_RECORDS_JSON [PACKAGE_RELATIVE_OUTPUT_DIR] [PARAMETERS_JSON]" >&2
  exit 2
fi
input="$1"
output="${2:-outputs/$(TZ=Asia/Tokyo date +%Y-%m-%d_%H-%M-%S)_ceemd}"
parameters="${3:-config/ceemd_parameters.json}"
[[ -f "$root/$input" ]] || { echo "Records JSON not found: $input" >&2; exit 2; }
[[ "$output" != /* && "$output" != *..* ]] || { echo "Output must be package-relative" >&2; exit 2; }
[[ ! -e "$root/$output" ]] || { echo "Output already exists: $output" >&2; exit 2; }
[[ -f "$root/$parameters" ]] || { echo "CEEMD settings not found: $parameters" >&2; exit 2; }
command -v docker >/dev/null || { echo "Docker Engine is required" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "Docker Engine is unavailable" >&2; exit 2; }
if ! docker image inspect delivery-ceemd:1 >/dev/null 2>&1; then
  docker build -t delivery-ceemd:1 -f "$root/ceemd/Dockerfile" "$root"
fi
mkdir -p "$root/$output/input" "$root/$output/results"
docker run --rm -v "$root:/workspace" -w /workspace delivery-ceemd:1 \
  python ceemd/prepare_imu.py "$input" "$output/input/imu_100hz.csv"
docker run --rm -v "$root:/workspace" -w /workspace delivery-ceemd:1 \
  python ekf_inekf_sbg_pipeline/pipeline/run_l04_ceemd.py \
  --input "$output/input/imu_100hz.csv" --output "$output/results" --parameters "$parameters"

echo "Results folder: $output"
