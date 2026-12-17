#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 SBG_PARSED.json OUTPUT_DIR" >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
input="$1"
out="$2"
mkdir -p "$out"

python3 "$root/pipeline/export_drift_queue_csv.py" "$input" --output-dir "$out"
python3 "$root/pipeline/export_sbg_true_heading_csv.py" "$input" --output "$out/true_heading_input.csv"
python3 "$root/pipeline/export_gps1_lever_arm_odom_csv.py" "$input" \
  --output "$out/odom_queue_gps1_lever_arm_input.csv" \
  --lever-arm 0.0 -1.485 -0.3208 \
  --attitude-source ekf_quat
python3 "$root/pipeline/export_raw_imu_ahrs_csv.py" \
  --imu-csv "$out/imu_queue_input.csv" \
  --imu-config "$root/config/imu_measurement_sample_std.yaml" \
  --output "$out/common_ahrs_roll_pitch.csv" \
  --time-constant-s 2.0 --roll-pitch-std-deg 0.5

echo "Prepared SBG estimator inputs in: $out"
