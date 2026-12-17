#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || $# -gt 5 ]]; then
  echo "Usage: bash online/start_lstm.sh REPO_RELATIVE_SBG_JSON [REPO_RELATIVE_MODEL_DIR] [REPO_RELATIVE_OUTPUT_CSV] [REPO_RELATIVE_PARAMETERS_JSON] [--flat-output]" >&2
  exit 2
fi
input="$1"
model="${2:-}"
if [[ -z "$model" ]]; then
  [[ -f "$root/config/active_model.txt" ]] || { echo "Active model setting not found" >&2; exit 2; }
  IFS= read -r model < "$root/config/active_model.txt" || [[ -n "$model" ]]
fi
[[ -n "$model" && "$model" != /* && "$model" != *..* ]] || {
  echo "Model setting must be a package-relative path without '..': $model" >&2; exit 2;
}
output="${3:-online/outputs/inekf_lstm.csv}"
parameters="${4:-config/gnss_outage_parameters.json}"
flat_output="${5:-}"
[[ -z "$flat_output" || "$flat_output" == "--flat-output" ]] || { echo "Unknown option: $flat_output" >&2; exit 2; }
[[ -f "$root/$input" ]] || { echo "Input not found: $input" >&2; exit 2; }
input_file="$(realpath "$root/$input")"
[[ -f "$root/$model/manifest.json" && -f "$root/$model/weights.pt" ]] || {
  echo "Model bundle not found: $model" >&2; exit 2;
}
[[ -f "$root/$parameters" ]] || { echo "Parameter file not found: $parameters" >&2; exit 2; }
command -v docker >/dev/null || { echo "Docker Engine is not installed in WSL Ubuntu" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "Docker Engine is not running or is inaccessible" >&2; exit 2; }
if ! docker image inspect online-inekf-lstm:dev >/dev/null 2>&1 || \
   ! docker run --rm online-inekf-lstm:dev python3 -c 'import scipy' >/dev/null 2>&1; then
  bash "$root/online/setup_lstm_environment.sh" "$model"
fi
docker run --rm -v "$root:/workspace" -v "$input_file:/input/sbg.json:ro" -w /workspace \
  online-inekf-lstm:dev bash -c '
    set -e
    bash online/build.sh >/dev/null
    python3 online/run.py /input/sbg.json --output "$3" --lstm-model "$2" --parameters "$4" ${5:+"$5"}
  ' _ "$input" "$model" "$output" "$parameters" "$flat_output"
