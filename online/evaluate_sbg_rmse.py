#!/usr/bin/env python3
"""Compare an InEKF CSV with SBG EKF_NAV/QUAT from the same drive."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "ekf_inekf_sbg_pipeline" / "pipeline"
sys.path.insert(0, str(PIPELINE))

from geodesy import ecef_to_enu, lla_to_ecef  # noqa: E402
from input_contract import Quality, classify_frame, iter_sbg_json_frames  # noqa: E402
from sbg_attitude_convention import (  # noqa: E402
    convert_sbg_quat_to_drift_matrix, get_convention,
)

CONVENTION = "body_to_nav__nav_NED_to_world_ENU__body_FRD_to_FLU"
LEVER_ARM_FLU_M = np.array([0.0, -1.485, -0.3208])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def source_attitudes_and_origin(log: Path) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    origin = None
    quaternions = {}
    for frame in iter_sbg_json_frames(log):
        name = frame.get("msg_name")
        if name == "SBG_ECOM_LOG_GPS1_POS" and origin is None:
            quality = classify_frame(frame)
            if quality is not None and quality.quality == Quality.VALID:
                position = frame["decoded"]["position"]
                origin = np.array([
                    float(position["latitude_deg"]),
                    float(position["longitude_deg"]),
                    float(position["altitude_msl_m"]) + float(position["undulation_m"]),
                ])
        elif name == "SBG_ECOM_LOG_EKF_QUAT" and frame.get("crc_ok") is True:
            decoded = frame.get("decoded", {})
            if decoded.get("solution_status", {}).get("attitude_valid") is True:
                q = decoded["quaternion"]
                quaternions[int(decoded["time_stamp_us"])] = np.array(
                    [float(q[key]) for key in ("q0", "q1", "q2", "q3")])
    if origin is None:
        raise ValueError("No valid GPS1 position was found")
    return origin, quaternions


def metric(rows: list[dict]) -> dict:
    def rmse(values):
        return math.sqrt(sum(value * value for value in values) / len(rows))

    if not rows:
        return {"count": 0}
    return {
        "count": len(rows),
        "position_horizontal_m": rmse(math.hypot(*row["position_center_error"][:2]) for row in rows),
        "position_3d_m": rmse(np.linalg.norm(row["position_center_error"]) for row in rows),
        "position_antenna_horizontal_m": rmse(math.hypot(*row["position_antenna_error"][:2]) for row in rows),
        "position_antenna_3d_m": rmse(np.linalg.norm(row["position_antenna_error"]) for row in rows),
        "velocity_horizontal_mps": rmse(math.hypot(*row["velocity_error"][:2]) for row in rows),
        "velocity_3d_mps": rmse(np.linalg.norm(row["velocity_error"]) for row in rows),
        "heading_deg": rmse(row["heading_error_deg"] for row in rows),
        "position_e_n_u_m": [rmse(row["position_center_error"][axis] for row in rows)
                             for axis in range(3)],
        "velocity_e_n_u_mps": [rmse(row["velocity_error"][axis] for row in rows)
                              for axis in range(3)],
    }


def evaluate(output: Path, reference: Path, manifest: Path, log: Path) -> dict:
    online = read_csv(output)
    sbg = read_csv(reference)
    if not online or not sbg:
        raise ValueError("Empty online or SBG reference CSV")
    reference_origin = np.array(json.loads(manifest.read_text(encoding="utf-8"))[
        "origin_lla_ellipsoid"], dtype=float)
    gps_origin, quaternions = source_attitudes_and_origin(log)
    shift = ecef_to_enu(lla_to_ecef(*gps_origin) - lla_to_ecef(*reference_origin),
                        reference_origin[0], reference_origin[1])
    stamps = [float(row["stamp"]) for row in sbg]
    convention = get_convention(CONVENTION)
    if convention is None:
        raise ValueError("Unknown SBG attitude convention")
    compared = []
    skipped_age = 0
    skipped_quaternion = 0
    ages = []
    for row in online:
        stamp = float(row["stamp"])
        index = bisect_right(stamps, stamp + 1e-9) - 1
        if index < 0 or stamp - stamps[index] > 0.1:
            skipped_age += 1
            continue
        ref = sbg[index]
        q = quaternions.get(round(stamps[index] * 1_000_000))
        if q is None:
            skipped_quaternion += 1
            continue
        rotation = convert_sbg_quat_to_drift_matrix(q, convention)
        estimated_position = np.array([float(row[key]) for key in
                                       ("x_east_m", "y_north_m", "z_up_m")]) + shift
        reference_center = np.array([float(ref[key]) for key in
                                     ("east_m", "north_m", "up_m")])
        reference_antenna = reference_center + rotation @ LEVER_ARM_FLU_M
        estimated_velocity = np.array([float(row[key]) for key in
                                       ("vx_east_mps", "vy_north_mps", "vz_up_mps")])
        reference_velocity = np.array([float(ref[key]) for key in
                                       ("ve_mps", "vn_mps", "vu_mps")])
        heading_error = (float(row["heading_deg"]) - float(ref["heading_deg"]) + 180) % 360 - 180
        compared.append({
            "stamp": stamp,
            "position_center_error": estimated_position - reference_center,
            "position_antenna_error": estimated_position - reference_antenna,
            "velocity_error": estimated_velocity - reference_velocity,
            "heading_error_deg": heading_error,
            "gnss_missing": row["gnss_position_missing"] == "1",
            "sbg_gnss_aided": all(ref[key] == "1" for key in
                                  ("gps1_pos_used", "gps1_vel_used", "gps1_hdt_used")),
        })
        ages.append(stamp - stamps[index])
    if not compared:
        raise ValueError("No comparable online and SBG rows")
    return {
        "online_csv": str(output.resolve()),
        "reference_csv": str(reference.resolve()),
        "online_rows": len(online),
        "reference_rows": len(sbg),
        "skipped_reference_age": skipped_age,
        "skipped_quaternion": skipped_quaternion,
        "reference_max_age_s": max(ages),
        "origin_shift_online_to_sbg_enu_m": shift.tolist(),
        "reference_point_note": "Online position uses GPS1 antenna; SBG EKF_NAV position uses its body reference point. Antenna metrics rotate the configured FLU lever arm using SBG EKF_QUAT.",
        "lever_arm_flu_m": LEVER_ARM_FLU_M.tolist(),
        "metrics": {
            "all": metric(compared),
            "gnss_position_fresh": metric([row for row in compared if not row["gnss_missing"]]),
            "gnss_position_missing": metric([row for row in compared if row["gnss_missing"]]),
            "sbg_gnss_aided": metric([row for row in compared if row["sbg_gnss_aided"]]),
        },
        "timeseries": [{
            "stamp": row["stamp"],
            "position_error_e_m": float(row["position_center_error"][0]),
            "position_error_n_m": float(row["position_center_error"][1]),
            "position_error_u_m": float(row["position_center_error"][2]),
            "velocity_error_e_mps": float(row["velocity_error"][0]),
            "velocity_error_n_mps": float(row["velocity_error"][1]),
            "velocity_error_u_mps": float(row["velocity_error"][2]),
            "heading_error_deg": float(row["heading_error_deg"]),
            "gnss_position_missing": int(row["gnss_missing"]),
            "sbg_gnss_aided": int(row["sbg_gnss_aided"]),
        } for row in compared],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("online_csv", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    from run import estimator_json
    with tempfile.TemporaryDirectory(prefix="sbg_eval_") as temporary:
        log = estimator_json(args.log.resolve(), Path(temporary))
        result = evaluate(args.online_csv, args.reference, args.reference_manifest, log)
    timeseries = result.pop("timeseries")
    time_path = args.online_csv.parent / "errors_by_time.csv"
    with time_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timeseries[0]))
        writer.writeheader()
        writer.writerows(timeseries)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved: {time_path}")


if __name__ == "__main__":
    main()
