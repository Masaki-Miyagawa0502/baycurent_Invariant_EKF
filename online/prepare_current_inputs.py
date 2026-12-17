#!/usr/bin/env python3
"""Prepare the adopted 100 Hz IMU and calibrated GPS1 position inputs."""

from __future__ import annotations

from bisect import bisect_right
import csv
import math
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


LEVER_ARM_BODY_M = (-1.485, 0.0, -0.3208)
HDT_CALIBRATION_DEG = -0.763
SOURCE_RATE_HZ = 200.0
FILTER_CUTOFF_HZ = 30.0
SOS = butter(2, FILTER_CUTOFF_HZ, btype="lowpass", fs=SOURCE_RATE_HZ,
             output="sos")


def lever_arm_enu(hdt: dict[str, str]) -> tuple[float, float, float]:
    """Match prepare_loop1_calibrated_position.lever_arm_enu."""
    yaw = math.radians(90.0 - (float(hdt["true_heading_deg"]) + HDT_CALIBRATION_DEG))
    pitch = math.radians(-float(hdt["pitch_deg"]))
    lx, ly, lz = LEVER_ARM_BODY_M
    x = math.cos(pitch) * lx + math.sin(pitch) * lz
    z = -math.sin(pitch) * lx + math.cos(pitch) * lz
    return (math.cos(yaw) * x - math.sin(yaw) * ly,
            math.sin(yaw) * x + math.cos(yaw) * ly, z)


def calibrate_positions(directory: Path) -> dict:
    source = directory / "odom_queue_gps1_lever_arm_input.csv"
    target = directory / "position_calibrated.csv"
    with (directory / "true_heading_input.csv").open(newline="", encoding="utf-8") as stream:
        hdt = list(csv.DictReader(stream))
    if not hdt:
        raise ValueError("Calibrated GPS1 position requires a valid GPS1_HDT observation")
    hdt_stamps = [float(row["stamp"]) for row in hdt]
    if any(b < a for a, b in zip(hdt_stamps, hdt_stamps[1:])):
        raise ValueError("GPS1_HDT timestamps are not ordered")
    origin_lever = lever_arm_enu(hdt[0])
    corrected = 0
    skipped_before_hdt = 0
    with source.open(newline="", encoding="utf-8") as src, target.open(
            "w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        required = ("seq", "stamp", "x", "y", "z", "std_x", "std_y", "std_z")
        if not reader.fieldnames or any(key not in reader.fieldnames for key in required):
            raise ValueError("GPS1 position CSV lacks required columns")
        writer = csv.writer(dst)
        writer.writerow(required)
        for row in reader:
            stamp = float(row["stamp"])
            index = bisect_right(hdt_stamps, stamp + 1e-8) - 1
            if index < 0:
                skipped_before_hdt += 1
                continue
            lever = lever_arm_enu(hdt[index])
            xyz = [float(row[key]) - lever[axis] + origin_lever[axis]
                   for axis, key in enumerate(("x", "y", "z"))]
            writer.writerow((corrected, f"{stamp:.9f}",
                             *(f"{value:.17g}" for value in xyz),
                             *(row[key] for key in ("std_x", "std_y", "std_z"))))
            corrected += 1
    if corrected == 0:
        raise ValueError("No GPS1 positions remain after HDT calibration")
    target.replace(source)
    return {"corrected_positions": corrected,
            "skipped_positions_before_first_valid_hdt": skipped_before_hdt,
            "heading_calibration_deg": HDT_CALIBRATION_DEG,
            "lever_arm_body_m": LEVER_ARM_BODY_M}


def filter_and_decimate_imu(directory: Path) -> dict:
    source = directory / "imu_queue_input.csv"
    target = directory / "imu_queue_100hz.csv"
    raw = np.loadtxt(source, delimiter=",", skiprows=1)
    if raw.ndim != 2 or raw.shape[1] != 8 or not np.isfinite(raw).all():
        raise ValueError("Invalid six-axis IMU input")
    stamps, axes = raw[:, 1], raw[:, 2:8]
    intervals = np.diff(stamps)
    if np.any(intervals <= 0):
        raise ValueError("IMU timestamps must increase")
    breaks = np.flatnonzero((intervals < .0035) | (intervals > .0065)) + 1
    filtered = np.empty_like(axes)
    selected_indices = []
    for start, end in zip(np.r_[0, breaks], np.r_[breaks, len(raw)]):
        segment = axes[start:end]
        zi = sosfilt_zi(SOS)[:, :, None] * segment[0][None, None, :]
        filtered[start:end], _ = sosfilt(SOS, segment, axis=0, zi=zi)
        selected_indices.extend(range(int(start), int(end), 2))
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seq", "stamp", "wx", "wy", "wz", "ax", "ay", "az"))
        for seq, index in enumerate(selected_indices):
            writer.writerow((seq, f"{stamps[index]:.9f}",
                             *(f"{value:.17g}" for value in filtered[index])))
    target.replace(source)
    return {"raw_imu_rows": len(raw), "filtered_imu_rows": len(selected_indices),
            "source_rate_hz": 200, "output_rate_hz": 100,
            "filter": "causal second-order Butterworth SOS, 30 Hz design cutoff",
            "continuous_segment_count": len(breaks) + 1}
