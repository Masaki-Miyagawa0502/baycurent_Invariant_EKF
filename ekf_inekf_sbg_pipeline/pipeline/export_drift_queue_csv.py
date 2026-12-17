#!/usr/bin/env python3
"""Export decoded SBG samples as CSV fixtures for C++ DRIFT queue tests."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from drift_queue_if import build_drift_queue_bundle


def export_imu(path: Path, bundle) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["seq", "stamp", "wx", "wy", "wz", "ax", "ay", "az"])
        for item in bundle.imu_queue:
            writer.writerow(
                [
                    item.header.seq,
                    f"{item.header.stamp:.9f}",
                    f"{item.angular_velocity[0]:.17g}",
                    f"{item.angular_velocity[1]:.17g}",
                    f"{item.angular_velocity[2]:.17g}",
                    f"{item.linear_acceleration[0]:.17g}",
                    f"{item.linear_acceleration[1]:.17g}",
                    f"{item.linear_acceleration[2]:.17g}",
                ]
            )


def export_odom(path: Path, bundle) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["seq", "stamp", "x", "y", "z"])
        for item in bundle.odom_queue:
            writer.writerow(
                [
                    item.header.seq,
                    f"{item.header.stamp:.9f}",
                    f"{item.translation[0]:.17g}",
                    f"{item.translation[1]:.17g}",
                    f"{item.translation[2]:.17g}",
                ]
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export DRIFT queue CSV fixtures.")
    parser.add_argument("input", type=Path, help="Input parsed SBG JSON or sbgECom binary log.")
    parser.add_argument("--output-dir", type=Path, default=Path("build/drift_queue_fixture"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_drift_queue_bundle(args.input)
    imu_path = args.output_dir / "imu_queue_input.csv"
    odom_path = args.output_dir / "odom_queue_input.csv"
    export_imu(imu_path, bundle)
    export_odom(odom_path, bundle)

    print(f"Wrote {imu_path} ({len(bundle.imu_queue)} IMU rows)")
    print(f"Wrote {odom_path} ({len(bundle.odom_queue)} odom rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

