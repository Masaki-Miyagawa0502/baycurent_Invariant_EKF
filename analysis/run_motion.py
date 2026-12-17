#!/usr/bin/env python3
"""Classify one HND SBG records JSON with the adopted A–N rules and plot it."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import analyze_gnss_turns as turns
import analyze_speed_change as speed_rules
import classify_A_to_N as pattern_rules
import complete_straight_turn_labels as motion_rules
import plot_20261103_A_to_N_routes as plotting

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "online"))
from records_stream import RecordsStream  # noqa: E402


def imu_turn_scores(source: Path, gnss_stamps: np.ndarray, window_s: float) -> np.ndarray:
    """Signed FRD yaw integral of the most recent continuous 100 Hz IMU window."""
    imu_time = []
    imu_wz = []
    for _, line in RecordsStream(source).events():
        if line.startswith("I,"):
            fields = line.rstrip().split(",")
            imu_time.append(float(fields[2]))
            imu_wz.append(-float(fields[5]))  # SBG +Z is opposite to FRD +Z.
    stamps = np.asarray(imu_time)
    wz = np.asarray(imu_wz)
    count = int(round(window_s * 100))
    result = np.full(len(gnss_stamps), np.nan)
    if len(stamps) < count:
        return result
    indices = np.searchsorted(stamps, gnss_stamps, side="right") - 1
    gap = np.r_[0, np.cumsum(np.abs(np.diff(stamps) - .01) > .002 + 1e-8)]
    cumulative = np.r_[0, np.cumsum(wz)]
    for i, index in enumerate(indices):
        if (index >= count - 1 and 0 <= gnss_stamps[i] - stamps[index] <= .012
                and gap[index] == gap[index - count + 1]):
            result[i] = math.degrees(.01 * (cumulative[index + 1] - cumulative[index - count + 1]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    args = parser.parse_args()
    groups = json.loads(args.parameters.read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
    expected_groups = {"data_continuity", "straight_turn_gnss", "straight_turn_imu",
                       "speed_change", "speed_bands", "transition"}
    if not isinstance(groups, dict) or set(groups) != expected_groups or any(
            not isinstance(value, dict) for value in groups.values()):
        parser.error(f"Motion settings require these groups: {sorted(expected_groups)}")
    config = {}
    for group in groups.values():
        if set(config) & set(group):
            parser.error("Motion parameter names must be unique across groups")
        config.update(group)
    required = {"min_course_speed_kmh", "max_gap_s", "course_window_half_s", "straight_rate_degps",
                "turn_rate_degps", "turn_net_deg", "turn_smooth_window_s", "turn_dwell_s",
                "turn_bridge_s", "speed_change_dwell_s", "speed_median_half_s",
                "low_min_kmh", "low_max_kmh",
                "medium_min_kmh", "medium_max_kmh", "band1_max_kmh",
                "event_context_s",
                "imu_turn_window_s", "imu_turn_threshold_deg", "speed_change_delta_threshold_kmh"}
    if set(config) != required or any(type(v) not in (int, float) or not math.isfinite(v)
                                      or v <= 0 for v in config.values()):
        parser.error("Motion parameters must contain all named positive finite values")
    if not (config["low_min_kmh"] < config["low_max_kmh"] <= config["medium_min_kmh"]
            < config["medium_max_kmh"] and config["low_min_kmh"] < config["band1_max_kmh"]
            <= config["medium_min_kmh"]):
        parser.error("Invalid speed bands")
    turns.MIN_COURSE_SPEED_KMH = config["min_course_speed_kmh"]
    turns.MAX_SAMPLE_GAP_S = config["max_gap_s"]
    turns.WINDOW_HALF_S = config["course_window_half_s"]
    turns.STRAIGHT_DEGPS = config["straight_rate_degps"]
    motion_rules.SPEED_LIMIT_KMH = config["min_course_speed_kmh"]
    motion_rules.STRAIGHT_RATE_DEGPS = config["straight_rate_degps"]
    motion_rules.TURN_RATE_DEGPS = config["turn_rate_degps"]
    motion_rules.TURN_NET_DEG = config["turn_net_deg"]
    motion_rules.WINDOW_S = config["turn_smooth_window_s"]
    motion_rules.DWELL_S = config["turn_dwell_s"]
    motion_rules.BRIDGE_S = config["turn_bridge_s"]
    speed_rules.MAX_GAP_S = config["max_gap_s"]
    speed_rules.SPEED_MEDIAN_HALF_S = config["speed_median_half_s"]
    pattern_rules.MAX_GAP_S = config["max_gap_s"]
    pattern_rules.LOW_MIN = config["low_min_kmh"]
    pattern_rules.LOW_MAX = config["low_max_kmh"]
    pattern_rules.MEDIUM_MIN = config["medium_min_kmh"]
    pattern_rules.MEDIUM_MAX = config["medium_max_kmh"]
    pattern_rules.EVENT_CONTEXT_S = config["event_context_s"]
    raw = turns.load_velocity(args.input)
    if len(raw) < 10:
        parser.error("At least 10 valid GNSS velocity observations are required")
    t = (raw[:, 0] - raw[0, 0]) * 1e-6
    rate = turns.course_rate(raw)
    data = np.column_stack((t, raw[:, 1:], rate))
    motion, _ = motion_rules.complete_labels(data, motion_rules.baseline_labels(data))
    smooth, slope = speed_rules.speed_and_slope(np.column_stack((t, raw[:, 1])))
    speed_change, speed_delta, _ = speed_rules.causal_four_second_labels(
        np.column_stack((t, raw[:, 1])),
        history_s=config["imu_turn_window_s"],
        delta_threshold_kmh=config["speed_change_delta_threshold_kmh"],
        dwell_s=config["speed_change_dwell_s"],
    )
    imu_turn = imu_turn_scores(args.input, raw[:, 0] * 1e-6, config["imu_turn_window_s"])
    changes = np.asarray(("undetermined", "steady", "accelerating", "decelerating"))[speed_change.astype(int)]
    run = args.input.stem
    frame = pd.DataFrame({
        "run": run, "device_timestamp_us": raw[:, 0].astype(np.int64),
        "elapsed_s": t, "gnss_speed_kmh": raw[:, 1],
        "smoothed_speed_kmh_1s": smooth, "gnss_course_deg": raw[:, 2],
        "latitude": raw[:, 3], "longitude": raw[:, 4],
        "course_rate_degps_3s": rate,
        "motion_label": np.asarray(("hold", "straight", "turn"))[motion],
        "speed_change_label": changes,
        "causal_4s_delta_speed_kmh": speed_delta,
        "imu_turn_4s_deg": imu_turn,
    })
    frame["previous_gnss_motion_label"] = frame["motion_label"]
    frame["motion_label"] = np.where(
        frame["motion_label"].eq("hold"), "hold",
        np.where(np.isfinite(imu_turn),
                 np.where(np.abs(imu_turn) >= config["imu_turn_threshold_deg"], "turn", "straight"),
                 "unavailable"))
    result = pattern_rules.classify_run(frame, band1_max_kmh=config["band1_max_kmh"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "motion_pattern_A_to_N.csv"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig")
    plotting.OUTPUT = args.output_dir
    plotting.plot_one(result, run)
    print(f"Labels: {csv_path}")


if __name__ == "__main__":
    main()
