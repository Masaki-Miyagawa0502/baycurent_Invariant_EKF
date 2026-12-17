#!/usr/bin/env python3
"""Prepare condition-matched InEKF/SBG teacher CSVs for one SBG drive."""
from bisect import bisect_right
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "ekf_inekf_sbg_pipeline" / "pipeline"
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(ROOT / "online"))
from geodesy import ecef_to_enu, lla_to_ecef
from input_contract import Quality, classify_frame, iter_sbg_json_frames
from sbg_attitude_convention import convert_sbg_quat_to_drift_quat, get_convention
from run import estimator_json, attach_position_accuracy
from prepare_current_inputs import calibrate_positions, filter_and_decimate_imu

CONVENTION = get_convention("body_to_nav__nav_NED_to_world_ENU__body_FRD_to_FLU")
RUNNER = ROOT / "ekf_inekf_sbg_pipeline/build/inekf_sbg_runner"
CONFIG = ROOT / "ekf_inekf_sbg_pipeline/config/inekf"
IMU_CONFIG = CONFIG / "imu_propagation.yaml"
POS_CONFIG = CONFIG / "position_correction.yaml"
HEADING_CONFIG = CONFIG / "initial_heading_sensor_x.yaml"
TEMPLATE = ROOT / "ekf_inekf_sbg_pipeline/output/l06_final_butter2_fc30_100hz_frd_cnn64_128_variational20_lr1e4_seed7_epoch57_20261105/dataset.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def references(path: Path):
    nav, quat = {}, {}
    origin = None
    for frame in iter_sbg_json_frames(path):
        if frame.get("crc_ok") is not True:
            continue
        d = frame.get("decoded", {})
        stamp = d.get("time_stamp_us")
        if not isinstance(stamp, int):
            continue
        if frame.get("msg_name") == "SBG_ECOM_LOG_GPS1_POS" and origin is None:
            quality = classify_frame(frame)
            if quality is not None and quality.quality == Quality.VALID:
                pos = d["position"]
                origin = [float(pos["latitude_deg"]), float(pos["longitude_deg"]),
                          float(pos["altitude_msl_m"]) + float(pos["undulation_m"])]
        if frame.get("msg_name") == "SBG_ECOM_LOG_EKF_NAV":
            s = d.get("solution_status", {})
            if s.get("position_valid") and s.get("velocity_valid"):
                nav[stamp] = d
        elif frame.get("msg_name") == "SBG_ECOM_LOG_EKF_QUAT":
            s = d.get("solution_status", {})
            if s.get("attitude_valid") and s.get("heading_valid"):
                quat[stamp] = d
    paired = sorted(nav.keys() & quat.keys())
    if not paired or origin is None:
        raise ValueError("Valid GPS1_POS and paired EKF_NAV/EKF_QUAT are required")
    return paired, nav, quat, origin


def make_segment(output: Path, sid: str, odom: list[dict], imu: list[dict],
                 heading: list[dict], ahrs: list[dict], paired: list[int], nav: dict,
                 quat: dict, origin: list[float], settings: dict) -> dict | None:
    start, end = float(odom[0]["stamp"]), float(odom[-1]["stamp"])
    selected_imu = [r for r in imu if start - .001 <= float(r["stamp"]) <= end + .011]
    if len(selected_imu) < settings["minimum_imu_samples_per_segment"]:
        return None
    times = [float(r["stamp"]) for r in selected_imu]
    if any(abs(b-a-.01) > .00200001 for a,b in zip(times,times[1:])):
        return None
    selected_heading = [r for r in heading if start - .001 <= float(r["stamp"]) <= end + .011]
    selected_ahrs = [r for r in ahrs if start - .001 <= float(r["stamp"]) <= end + .011]
    if not selected_heading or not selected_ahrs:
        return None
    index = bisect_right(paired, round(start * 1e6)) - 1
    if index < 0 or start - paired[index] * 1e-6 > settings["maximum_reference_age_s"]:
        return None
    n, q = nav[paired[index]], quat[paired[index]]
    pos = n["position"]
    ellipsoid = (float(pos["latitude_deg"]), float(pos["longitude_deg"]),
                 float(pos["altitude_msl_m"]) + float(pos["undulation_m"]))
    xyz = ecef_to_enu(lla_to_ecef(*ellipsoid) - lla_to_ecef(*origin), origin[0], origin[1])
    vel = n["velocity_ned_mps"]
    raw_q = q["quaternion"]
    initial_q = convert_sbg_quat_to_drift_quat(
        np.array([float(raw_q[k]) for k in ("q0", "q1", "q2", "q3")]), CONVENTION)
    folder = output / "segments" / sid
    folder.mkdir(parents=True)
    write_csv(folder / "imu.csv", selected_imu)
    write_csv(folder / "odom.csv", odom[1:])
    write_csv(folder / "heading.csv", selected_heading)
    write_csv(folder / "initial_heading.csv", selected_heading[:1])
    write_csv(folder / "roll_pitch.csv", selected_ahrs)
    state = dict(zip(("stamp", "x", "y", "z", "vx", "vy", "vz", "qw", "qx", "qy", "qz"),
                     (start, *xyz, float(vel["east"]), float(vel["north"]),
                      -float(vel["down"]), *initial_q)))
    write_csv(folder / "initial_state.csv", [state])
    command = [str(RUNNER), str(folder / "imu.csv"), str(folder / "odom.csv"),
               str(IMU_CONFIG), str(POS_CONFIG), str(folder / "inekf.csv"),
               str(folder / "heading.csv"), str(HEADING_CONFIG),
               "--initial-heading", str(folder / "initial_heading.csv"),
               str(HEADING_CONFIG), "--initial-state-csv", str(folder / "initial_state.csv"),
               "--start-time", str(start), "--output-rate-hz", "30",
               "--roll-pitch-csv", str(folder / "roll_pitch.csv"),
               "--imu-shadow-csv", str(folder / "shadow.csv"),
               "--gnss-teacher-csv", str(folder / "raw_teacher.csv")]
    result = subprocess.run(command, capture_output=True, text=True)
    (folder / "runner.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{sid}: teacher runner failed: {result.stderr[-1200:]}")
    raw = np.loadtxt(folder / "raw_teacher.csv", delimiter=",", skiprows=1, ndmin=2)
    raw = raw[(raw[:,0] >= start + settings["minimum_label_history_s"]) &
              (raw[:,0] <= end + .011)]
    if not len(raw):
        return None
    enu = raw[:, [0,15,16,17,18,19,20]]
    state_rows = np.atleast_1d(np.genfromtxt(
        folder / "inekf.csv", delimiter=",", names=True, encoding="utf-8-sig"))
    state_stamps = np.asarray(state_rows["stamp"], dtype=float)
    indices = np.searchsorted(state_stamps, enu[:,0] - 1e-9, side="right") - 1
    if np.any(indices < 0) or np.max(enu[:,0] - state_stamps[indices]) > 1/30 + .006:
        raise ValueError(f"{sid}: causal attitude unavailable")
    rotations = Rotation.from_quat(np.column_stack(
        (state_rows["qx"][indices], state_rows["qy"][indices],
         state_rows["qz"][indices], state_rows["qw"][indices])))
    flip = np.array((1.0, -1.0, -1.0))
    body = np.column_stack((rotations.inv().apply(enu[:,1:4]) * flip,
                            rotations.inv().apply(enu[:,4:7]) * flip))
    labels = folder / "labels_frd.csv"
    with labels.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("stamp", "dp_e", "dp_n", "dp_u", "dv_e", "dv_n", "dv_u"))
        writer.writerows(np.column_stack((enu[:,0], body)))
    return {"id": sid, "split": "train", "imu_csv": str((folder / "imu.csv").relative_to(output)),
            "label_csv": str(labels.relative_to(output)), "label_rows": len(enu)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--parameters", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.run_id):
        parser.error("RUN_ID may contain letters, digits, and underscores")
    if args.output.exists():
        parser.error("Output directory already exists")
    settings = json.loads(args.parameters.read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
    if set(settings) != {"minimum_gnss_events_per_segment", "maximum_gnss_interval_s",
                         "minimum_gnss_interval_s", "maximum_reference_age_s",
                         "minimum_imu_samples_per_segment", "minimum_label_history_s"}:
        parser.error("Training data parameters have unexpected keys")
    if not RUNNER.is_file():
        parser.error("Build teacher runner first: bash delivery/build_teacher_runner.sh")
    args.output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="training_inputs_") as temporary:
        temp = Path(temporary)
        frames = estimator_json(args.input.resolve(), temp)
        raw_dir, gated = temp / "raw", temp / "gated"
        subprocess.run(["bash", str(ROOT / "ekf_inekf_sbg_pipeline/scripts/prepare_sbg_input.sh"),
                        str(frames), str(raw_dir)], check=True)
        gnss = json.loads((ROOT / "config/gnss_outage_parameters.json").read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
        subprocess.run([sys.executable, str(PIPELINE / "gnss_gate.py"), str(frames),
                        str(raw_dir), str(gated), "--max-position-age-s",
                        str(gnss["max_position_age_s"]), "--max-hdt-age-s",
                        str(gnss["max_hdt_age_s"]), "--freshness-epsilon-s",
                        str(gnss["freshness_epsilon_s"])], check=True)
        attach_position_accuracy(frames, gated)
        calibrate_positions(gated)
        filter_and_decimate_imu(gated)
        paired, nav, quat, origin = references(frames)
        imu = read_csv(gated / "imu_queue_input.csv")
        odom = read_csv(gated / "odom_queue_gps1_lever_arm_input.csv")
        heading = read_csv(gated / "true_heading_input.csv")
        ahrs = read_csv(gated / "common_ahrs_roll_pitch.csv")
        intervals = []
        current = []
        for row in odom:
            stamp = float(row["stamp"])
            index = bisect_right(paired, round(stamp * 1e6)) - 1
            valid = index >= 0 and 0 <= stamp - paired[index] * 1e-6 <= settings["maximum_reference_age_s"]
            if current and (not valid or not settings["minimum_gnss_interval_s"] <=
                            stamp - float(current[-1]["stamp"]) <= settings["maximum_gnss_interval_s"]):
                intervals.append(current)
                current = []
            if valid:
                current.append(row)
        if current:
            intervals.append(current)
        entries = []
        for interval in intervals:
            if len(interval) < settings["minimum_gnss_events_per_segment"]:
                continue
            sid = f"{args.run_id}_s{len(entries):03d}"
            entry = make_segment(args.output, sid, interval, imu, heading, ahrs,
                                 paired, nav, quat, origin, settings)
            if entry:
                entries.append(entry)
                print(f"{sid}: {entry['label_rows']} labels", flush=True)
        if not entries:
            raise ValueError("No valid training segment; check GNSS/HDT continuity and 4-second history")
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    metadata_keys = ("schema", "label_rate_hz", "target_sign", "model_config",
                     "input_normalization", "input_normalization_window_seconds",
                     "model_output_names", "model_output_units", "model_output_frame",
                     "model_output_sign", "target_transform", "input_preprocessing")
    dataset = {key: template[key] for key in metadata_keys}
    dataset["target_definition"] = (
        "Condition-matched 100 Hz InEKF GNSS teacher: GNSS correction minus causal "
        "pre-update state, rotated from ENU to SBG FRD with the previous InEKF attitude. "
        "SBG EKF_NAV/EKF_QUAT initialize each continuous GNSS segment; only labels "
        "after four seconds of 100 Hz IMU history are retained.")
    dataset["voyages"] = [{k:v for k,v in entry.items() if k != "label_rows"} for entry in entries]
    dataset["source_drive_json"] = str(args.input)
    dataset["training_data_parameters"] = settings
    dataset["heading_source"] = "GPS1_HDT valid observations; no fallback"
    (args.output / "dataset.json").write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    print(f"Dataset: {args.output / 'dataset.json'}; segments: {len(entries)}")


if __name__ == "__main__":
    main()
