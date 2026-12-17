#!/usr/bin/env python3
"""Generate the complementary-AHRS roll/pitch observation used by both filters."""

from __future__ import annotations

import argparse
import ast
import csv
import math
from pathlib import Path

import numpy as np

IMU_TO_BODY = np.diag([1.0, -1.0, -1.0])


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quaternion_multiply(a, b):
    w, x, y, z = a
    bw, bx, by, bz = b
    return (
        w * bw - x * bx - y * by - z * bz,
        w * bx + x * bw + y * bz - z * by,
        w * by - x * bz + y * bw + z * bx,
        w * bz + x * by - y * bx + z * bw,
    )


def normalize(quaternion):
    norm = math.sqrt(sum(value * value for value in quaternion))
    return tuple(value / norm for value in quaternion)


def delta_quaternion(wx: float, wy: float, wz: float, dt: float):
    angle = math.sqrt(wx * wx + wy * wy + wz * wz) * dt
    if angle < 1e-12:
        return normalize((1.0, 0.5 * wx * dt, 0.5 * wy * dt, 0.5 * wz * dt))
    scale = math.sin(angle / 2.0) / (angle / dt)
    return math.cos(angle / 2.0), scale * wx, scale * wy, scale * wz


def rpy_to_quaternion(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def quaternion_to_rpy(quaternion):
    w, x, y, z = quaternion
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def load_vector(config_path: Path, section: str, key: str) -> np.ndarray:
    active_section = ""
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.endswith(":") and ":" not in line[:-1]:
            active_section = line[:-1]
            continue
        if active_section == section and line.startswith(f"{key}:"):
            value = ast.literal_eval(line.split(":", 1)[1].strip())
            return np.asarray(value, dtype=float)
    raise ValueError(f"Missing {section}.{key} in {config_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imu-csv", type=Path, required=True)
    parser.add_argument("--imu-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-constant-s", type=float, default=2.0)
    parser.add_argument("--roll-pitch-std-deg", type=float, default=0.5)
    args = parser.parse_args()

    gyro_bias = load_vector(args.imu_config, "priors", "gyroscope_bias")
    accel_bias = load_vector(args.imu_config, "priors", "accelerometer_bias")
    with args.imu_csv.open(newline="", encoding="utf-8") as stream:
        imu_rows = list(csv.DictReader(stream))

    output_rows = []
    quaternion = None
    previous_stamp = None
    for row in imu_rows:
        stamp = float(row["stamp"])
        angular_velocity = (
            IMU_TO_BODY
            @ np.asarray([float(row["wx"]), float(row["wy"]), float(row["wz"])])
            - gyro_bias
        )
        acceleration = (
            IMU_TO_BODY
            @ np.asarray([float(row["ax"]), float(row["ay"]), float(row["az"])])
            - accel_bias
        )
        valid_acceleration = np.linalg.norm(acceleration) > 1e-6
        accel_roll = (
            math.atan2(acceleration[1], acceleration[2])
            if valid_acceleration
            else 0.0
        )
        accel_pitch = (
            math.atan2(-acceleration[0], math.hypot(acceleration[1], acceleration[2]))
            if valid_acceleration
            else 0.0
        )

        if quaternion is None:
            quaternion = rpy_to_quaternion(accel_roll, accel_pitch, 0.0)
        else:
            dt = max(0.0, min(stamp - previous_stamp, 0.1))
            quaternion = normalize(
                quaternion_multiply(
                    quaternion,
                    delta_quaternion(*angular_velocity, dt),
                )
            )
            roll, pitch, yaw = quaternion_to_rpy(quaternion)
            if valid_acceleration:
                gain = dt / (args.time_constant_s + dt)
                roll = wrap(roll + gain * wrap(accel_roll - roll))
                pitch = wrap(pitch + gain * wrap(accel_pitch - pitch))
                quaternion = normalize(rpy_to_quaternion(roll, pitch, yaw))

        roll, pitch, _ = quaternion_to_rpy(quaternion)
        output_rows.append(
            {
                "seq": int(float(row["seq"])),
                "stamp": stamp,
                "roll_rad": roll,
                "pitch_rad": pitch,
                "std_rad": math.radians(args.roll_pitch_std_deg),
            }
        )
        previous_stamp = stamp

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {args.output} ({len(output_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
