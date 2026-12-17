#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash delivery/run_offline.sh PACKAGE_RELATIVE_SBG_JSON [NEW_PACKAGE_RELATIVE_OUTPUT_DIR]" >&2
  exit 2
fi
input="$1"
output="${2:-outputs/$(TZ=Asia/Tokyo date +%Y-%m-%d_%H-%M-%S)_offline}"
[[ -f "$root/$input" ]] || { echo "Input JSON not found: $input" >&2; exit 2; }
[[ "$output" != /* && "$output" != *..* ]] || { echo "Output must be package-relative" >&2; exit 2; }
[[ ! -e "$root/$output" ]] || { echo "Output already exists: $output" >&2; exit 2; }
[[ -f "$root/config/offline_evaluation_parameters.json" ]] || { echo "Offline evaluation settings not found" >&2; exit 2; }
docker info >/dev/null 2>&1 || { echo "Docker Engine is unavailable" >&2; exit 2; }
if ! docker image inspect online-inekf-lstm:dev >/dev/null 2>&1; then
  bash "$root/online/setup_lstm_environment.sh"
fi
mkdir -p "$root/$output/input" "$root/$output/reference" \
  "$root/$output/with_LSTM" "$root/$output/without_LSTM" "$root/$output/comparison"
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 delivery/prepare_offline.py "$input" "$output/input/prepared.json" \
  --parameters config/offline_evaluation_parameters.json
mv "$root/$output/input/prepared.manifest.json" "$root/$output/input/dropout_settings.json"
bash "$root/online/start_lstm.sh" "$output/input/prepared.json" "" \
  "$output/with_LSTM/estimated_state.csv" "config/gnss_outage_parameters.json" "--flat-output"
state="$output/with_LSTM/estimated_state.csv"
[[ -f "$root/$state" ]] || { echo "LSTM state CSV not found: $state" >&2; exit 1; }
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 reference/generate_reference.py "$input" --output-dir "$output/reference"
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 online/evaluate_sbg_rmse.py "$state" \
  --reference "$output/reference/sbg_ekf_reference.csv" \
  --reference-manifest "$output/reference/sbg_ekf_reference_manifest.json" --log "$input"
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 delivery/summarize_error.py "$output/with_LSTM/errors_by_time.csv"
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev bash -c '
  python3 online/run.py "$1" --no-realtime --flat-output --output "$2" --parameters config/gnss_outage_parameters.json
' _ "$output/input/prepared.json" "$output/without_LSTM/estimated_state.csv"
baseline="$output/without_LSTM/estimated_state.csv"
[[ -f "$root/$baseline" ]] || { echo "Baseline state CSV not found: $baseline" >&2; exit 1; }
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 online/evaluate_sbg_rmse.py "$baseline" \
  --reference "$output/reference/sbg_ekf_reference.csv" \
  --reference-manifest "$output/reference/sbg_ekf_reference_manifest.json" --log "$input"
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 delivery/summarize_error.py "$output/without_LSTM/errors_by_time.csv"
docker run --rm -v "$root:/workspace" -w /workspace online-inekf-lstm:dev \
  python3 delivery/compare_lstm_error.py "$output/without_LSTM/errors_by_time.csv" \
  "$output/with_LSTM/errors_by_time.csv" --output-dir "$output/comparison"
mv "$root/$output/reference/sbg_ekf_reference_manifest.json" \
  "$root/$output/reference/reference_settings.json"
echo "Offline evaluation results: $root/$output"

echo "Results folder: $output"
