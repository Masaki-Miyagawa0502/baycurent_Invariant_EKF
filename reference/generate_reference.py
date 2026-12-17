#!/usr/bin/env python3
"""Create a matching SBG reference CSV and manifest from one driving log."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ekf_inekf_sbg_pipeline" / "pipeline"))
sys.path.insert(0, str(ROOT / "online"))
from geodesy import ecef_to_enu, lla_to_ecef
from input_contract import iter_sbg_json_frames
from sbg_attitude_convention import (convert_sbg_quat_to_drift_matrix,
                                     get_convention, heading_from_world_body_matrix)

CONVENTION = get_convention("body_to_nav__nav_NED_to_world_ENU__body_FRD_to_FLU")
HEADER = ("stamp", "latitude_deg", "longitude_deg", "altitude_msl_m", "east_m",
          "north_m", "up_m", "ve_mps", "vn_mps", "vu_mps", "heading_deg",
          "yaw_enu_rad", "speed_kmh", "gps1_pos_used", "gps1_vel_used", "gps1_hdt_used")


def generate(log: Path, output_dir: Path) -> tuple[Path, Path]:
    from run import estimator_json
    with tempfile.TemporaryDirectory(prefix="sbg_reference_") as temporary:
        source = estimator_json(log.resolve(), Path(temporary))
        nav, quat = {}, {}
        seen_nav = seen_quat = 0
        for frame in iter_sbg_json_frames(source):
            if frame.get("crc_ok") is not True:
                continue
            name = frame.get("msg_name")
            decoded = frame.get("decoded", {})
            stamp = decoded.get("time_stamp_us")
            if stamp is None:
                continue
            if name == "SBG_ECOM_LOG_EKF_NAV":
                seen_nav += 1
                nav[int(stamp)] = decoded
            elif name == "SBG_ECOM_LOG_EKF_QUAT":
                seen_quat += 1
                quat[int(stamp)] = decoded
    paired = sorted(nav.keys() & quat.keys())
    if not paired:
        raise ValueError("No paired SBG EKF_NAV/EKF_QUAT observations")
    rows = []
    origin = None
    for stamp in paired:
        n, q = nav[stamp], quat[stamp]
        status = n.get("solution_status", {})
        qs = q.get("solution_status", {})
        if not (status.get("position_valid") and status.get("velocity_valid")
                and qs.get("attitude_valid") and qs.get("heading_valid")):
            continue
        pos = n["position"]
        lla = (float(pos["latitude_deg"]), float(pos["longitude_deg"]),
               float(pos["altitude_msl_m"]) + float(pos["undulation_m"]))
        if origin is None:
            origin = lla
        enu = ecef_to_enu(lla_to_ecef(*lla) - lla_to_ecef(*origin), origin[0], origin[1])
        velocity = n["velocity_ned_mps"]
        ve, vn, vu = (float(velocity["east"]), float(velocity["north"]),
                      -float(velocity["down"]))
        raw_q = q["quaternion"]
        rotation = convert_sbg_quat_to_drift_matrix(
            np.array([float(raw_q[k]) for k in ("q0", "q1", "q2", "q3")]), CONVENTION)
        heading = heading_from_world_body_matrix(rotation)
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        rows.append((stamp / 1_000_000, pos["latitude_deg"], pos["longitude_deg"],
                     pos["altitude_msl_m"], *enu, ve, vn, vu, heading, yaw,
                     math.hypot(ve, vn) * 3.6,
                     *(int(bool(status.get(k))) for k in
                       ("gps1_pos_used", "gps1_vel_used", "gps1_hdt_used"))))
    if not rows:
        raise ValueError("No valid paired SBG reference observations")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sbg_ekf_reference.csv"
    manifest_path = output_dir / "sbg_ekf_reference_manifest.json"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
    def displayed_path(path: Path) -> str:
        resolved = path.resolve()
        return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)

    manifest = {
        "schema": "i04-sbg-ekf-reference-v1",
        "source_log": displayed_path(log),
        "reference_csv": displayed_path(csv_path),
        "source_messages": ["SBG_ECOM_LOG_EKF_NAV", "SBG_ECOM_LOG_EKF_QUAT"],
        "purpose": "Evaluation reference only; never an InEKF or LSTM input",
        "origin_lla_ellipsoid": list(origin),
        "first_stamp_s": rows[0][0],
        "last_stamp_s": rows[-1][0],
        "counts": {"seen_SBG_ECOM_LOG_EKF_QUAT": seen_quat,
                   "seen_SBG_ECOM_LOG_EKF_NAV": seen_nav,
                   "paired": len(paired), "valid_rows": len(rows)},
        "unpaired_messages": seen_nav + seen_quat - 2 * len(paired),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    return csv_path, manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="SBG frames JSON or HND SBG records JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    csv_path, manifest_path = generate(args.log, args.output_dir)
    print(f"Reference CSV: {csv_path}\nReference manifest: {manifest_path}")
