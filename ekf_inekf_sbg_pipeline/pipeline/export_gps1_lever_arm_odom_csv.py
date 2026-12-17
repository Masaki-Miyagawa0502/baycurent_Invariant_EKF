#!/usr/bin/env python3
"""Export GPS1_POS corrected from antenna position to body/reference point."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

try:
    from geodesy import ecef_to_enu, lla_to_ecef
except ModuleNotFoundError:
    from pipeline.geodesy import ecef_to_enu, lla_to_ecef

try:
    from sbg_attitude_convention import convert_sbg_quat_to_drift_matrix, get_convention
except ModuleNotFoundError:
    from tools.sbg_attitude_convention import convert_sbg_quat_to_drift_matrix, get_convention


def load_gps1_pos_and_hdt(path: Path):
    document = json.loads(path.read_text(encoding="utf-8"))
    gps_rows = []
    hdt_rows = []
    for frame in document.get("frames", []):
        if not frame.get("crc_ok", True):
            continue
        decoded = frame.get("decoded", {})
        msg_name = frame.get("msg_name")
        if msg_name == "SBG_ECOM_LOG_GPS1_POS":
            status_type = decoded.get("status_type", {})
            raw = int(status_type.get("raw", status_type) if status_type is not None else 0)
            if (raw & 0x3F) != 0 or ((raw >> 6) & 0x3F) == 0:
                continue
            position = decoded["position"]
            accuracy = decoded["accuracy_m"]
            gps_rows.append(
                {
                    "stamp": decoded["time_stamp_us"] * 1e-6,
                    "lat": float(position["latitude_deg"]),
                    "lon": float(position["longitude_deg"]),
                    "alt": float(position["altitude_msl_m"]),
                    "std_east": float(accuracy["longitude"]),
                    "std_north": float(accuracy["latitude"]),
                    "std_up": float(accuracy["altitude"]),
                }
            )
        elif msg_name == "SBG_ECOM_LOG_GPS1_HDT":
            status = decoded.get("status", {})
            if status.get("status_code") != 0 or not status.get("baseline_valid", False):
                continue
            hdt_rows.append(
                {
                    "stamp": decoded["time_stamp_us"] * 1e-6,
                    "heading": float(decoded["true_heading_deg"]),
                    "pitch": float(decoded.get("pitch_deg", 0.0)),
                }
            )
    return gps_rows, hdt_rows


def load_gps1_pos_hdt_and_quat(path: Path):
    document = json.loads(path.read_text(encoding="utf-8"))
    gps_rows, hdt_rows = load_gps1_pos_and_hdt(path)
    quat_rows = []
    for frame in document.get("frames", []):
        if frame.get("msg_name") != "SBG_ECOM_LOG_EKF_QUAT" or not frame.get("crc_ok", True):
            continue
        decoded = frame.get("decoded", {})
        status = decoded.get("solution_status", {})
        if not status.get("attitude_valid"):
            continue
        q = decoded["quaternion"]
        quat_rows.append(
            {
                "stamp": decoded["time_stamp_us"] * 1e-6,
                "q": np.array([q["q0"], q["q1"], q["q2"], q["q3"]], dtype=float),
            }
        )
    return gps_rows, hdt_rows, quat_rows


def nearest(rows, stamp: float, max_dt: float):
    if not rows:
        return None
    stamps = np.array([row["stamp"] for row in rows], dtype=float)
    index = int(np.argmin(np.abs(stamps - stamp)))
    if abs(float(stamps[index] - stamp)) > max_dt:
        return None
    return rows[index]


def rotation_body_to_enu(true_heading_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = math.radians(90.0 - true_heading_deg)
    pitch = math.radians(pitch_deg)
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    cp = math.cos(-pitch)
    sp = math.sin(-pitch)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    return rz @ ry


def corrected_positions(
    gps_rows,
    hdt_rows,
    lever_arm_body: np.ndarray,
    max_dt: float,
    quat_rows=None,
    attitude_convention_name: str | None = None,
):
    if not gps_rows:
        raise RuntimeError("No GPS1_POS rows found.")
    ref_ecef = lla_to_ecef(gps_rows[0]["lat"], gps_rows[0]["lon"], gps_rows[0]["alt"])
    ref_lat = gps_rows[0]["lat"]
    ref_lon = gps_rows[0]["lon"]
    absolute_rows = []
    for gps in gps_rows:
        hdt = nearest(hdt_rows, gps["stamp"], max_dt)
        gps_enu = ecef_to_enu(
            lla_to_ecef(gps["lat"], gps["lon"], gps["alt"]) - ref_ecef,
            ref_lat,
            ref_lon,
        )
        if quat_rows is not None:
            quat = nearest(quat_rows, gps["stamp"], max_dt)
            if quat is None:
                continue
            convention = get_convention(attitude_convention_name or "")
            if convention is None:
                raise ValueError(f"Unknown attitude convention: {attitude_convention_name}")
            rotation = convert_sbg_quat_to_drift_matrix(quat["q"], convention)
        else:
            if hdt is None:
                continue
            rotation = rotation_body_to_enu(hdt["heading"], hdt["pitch"])
        lever_arm_enu = rotation @ lever_arm_body
        reference_point_enu = gps_enu - lever_arm_enu
        absolute_rows.append(
            {
                "stamp": gps["stamp"],
                "position": reference_point_enu,
                "std_east": gps["std_east"],
                "std_north": gps["std_north"],
                "std_up": gps["std_up"],
            }
        )
    if not absolute_rows:
        raise RuntimeError("No synchronized GPS1_POS/GPS1_HDT rows found.")
    return absolute_rows


def write_odom(path: Path, rows) -> None:
    origin = rows[0]["position"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["seq", "stamp", "x", "y", "z", "std_x", "std_y", "std_z"])
        for seq, row in enumerate(rows):
            position = row["position"] - origin
            writer.writerow(
                [
                    seq,
                    f"{row['stamp']:.9f}",
                    f"{position[0]:.17g}",
                    f"{position[1]:.17g}",
                    f"{position[2]:.17g}",
                    f"{row['std_east']:.17g}",
                    f"{row['std_north']:.17g}",
                    f"{row['std_up']:.17g}",
                ]
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export GPS1_POS with a body-frame lever-arm correction.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("build/drift_queue_fixture/odom_queue_gps1_lever_arm_input.csv"))
    parser.add_argument("--lever-arm", type=float, nargs=3, metavar=("X", "Y", "Z"), default=[0.0, -1.485, 0.3208])
    parser.add_argument("--attitude-source", choices=["hdt", "ekf_quat"], default="ekf_quat")
    parser.add_argument(
        "--attitude-convention",
        default="body_to_nav__nav_NED_to_world_ENU__body_FRD_to_FLU",
    )
    parser.add_argument("--max-dt", type=float, default=0.05)
    args = parser.parse_args()

    gps_rows, hdt_rows, quat_rows = load_gps1_pos_hdt_and_quat(args.input)
    rows = corrected_positions(
        gps_rows,
        hdt_rows,
        np.array(args.lever_arm, dtype=float),
        args.max_dt,
        quat_rows=quat_rows if args.attitude_source == "ekf_quat" else None,
        attitude_convention_name=args.attitude_convention,
    )
    write_odom(args.output, rows)
    print(f"Wrote {args.output} ({len(rows)} GPS1 lever-arm corrected rows)")
    print(f"Lever arm body xyz: {args.lever_arm}")
    print(f"Attitude source: {args.attitude_source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
