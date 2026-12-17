#!/usr/bin/env python3
"""I02: quality-checked GNSS gate for the DRIFT replay input boundary.

The output directory has the same CSV names expected by run_inekf.sh.  The
position source is the raw GPS antenna ENU queue, never SBG EKF_QUAT or HDT.
Intervals are half-open [start, end) in the SBG sensor clock (seconds).
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path

try:
    from input_contract import Quality, classify_frame, iter_sbg_json_frames
except ModuleNotFoundError:
    from pipeline.input_contract import Quality, classify_frame, iter_sbg_json_frames

POSITION = "gnss_position"
HDT = "hdt"
CHANNEL_FILES = {POSITION: "odom_queue_input.csv", HDT: "true_heading_input.csv"}
FRESHNESS_EPS_S = 1e-9


def tick(stamp: float) -> int:
    if not math.isfinite(stamp) or stamp < 0:
        raise ValueError(f"Invalid sensor timestamp: {stamp}")
    return round(stamp * 1_000_000)


def validate_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    result = sorted(intervals)
    for index, (start, end) in enumerate(result):
        tick(start)
        tick(end)
        if start >= end or (index and start < result[index - 1][1]):
            raise ValueError("Outage intervals must be nonempty and nonoverlapping")
    return result


def phase(stamp: float, intervals: list[tuple[float, float]]) -> str:
    """Normal, fully blocked, or recovered after the first completed outage."""
    for start, end in intervals:
        if stamp < start:
            return "recovered" if start != intervals[0][0] else "normal"
        if stamp < end:
            return "outage"
    return "recovered" if intervals else "normal"


def collect_quality(log: Path) -> tuple[dict[str, set[int]], dict[str, set[int]], dict, dict]:
    valid = {channel: set() for channel in CHANNEL_FILES}
    bad = {channel: set() for channel in CHANNEL_FILES}
    raw_events = {channel: {} for channel in CHANNEL_FILES}
    counts: Counter = Counter()
    for frame in iter_sbg_json_frames(log):
        item = classify_frame(frame)
        if item is None or item.channel not in valid:
            continue
        counts[(item.channel, item.quality.value)] += 1
        if item.stamp_s is None:
            continue
        key = tick(item.stamp_s)
        (valid if item.quality == Quality.VALID else bad)[item.channel].add(key)
        raw_events[item.channel][key] = (raw_events[item.channel].get(key, True)
                                          and item.quality == Quality.VALID)
    for channel in valid:
        valid[channel].difference_update(bad[channel])  # reject ambiguous timestamps
    return valid, bad, {channel: {quality: counts[(channel, quality)] for quality in
                                ("valid", "invalid", "missing")} for channel in valid}, raw_events


def gate_csv(source: Path, target: Path, channel: str, valid: set[int], bad: set[int],
             intervals: list[tuple[float, float]]) -> dict:
    counts: Counter = Counter()
    first_after = None
    with source.open(newline="", encoding="utf-8") as src, target.open(
            "w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        if not reader.fieldnames or "stamp" not in reader.fieldnames:
            raise ValueError(f"CSV lacks stamp: {source}")
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        previous = -math.inf
        for row in reader:
            stamp = float(row["stamp"])
            if stamp < previous:
                raise ValueError(f"Nonmonotonic {channel} CSV: {source}")
            previous = stamp
            key = tick(stamp)
            state = phase(stamp, intervals)
            counts["source"] += 1
            if state == "outage":
                counts["blocked_outage"] += 1
            elif key in bad or key not in valid:
                counts["blocked_quality"] += 1
            else:
                writer.writerow(row)
                counts["passed"] += 1
                counts[f"passed_{state}"] += 1
                if state == "recovered" and first_after is None:
                    first_after = stamp
    return {**counts, "first_recovered_stamp_s": first_after}


def write_state_timeline(directory: Path, intervals: list[tuple[float, float]],
                         max_position_age_s: float, max_hdt_age_s: float,
                         freshness_epsilon_s: float = FRESHNESS_EPS_S,
                         raw_events: dict | None = None,
                         use_status_for_health: bool = True,
                         use_age_for_health: bool = True) -> dict:
    """Causal channel health at each IMU stamp; never inspect future samples."""
    if max_position_age_s <= 0 or max_hdt_age_s <= 0:
        raise ValueError("Freshness ages must be positive")
    if not math.isfinite(freshness_epsilon_s) or freshness_epsilon_s < 0:
        raise ValueError("freshness_epsilon_s must be finite and non-negative")
    if raw_events is None:
        raise ValueError("Raw GNSS arrival events are required")
    events = {channel: sorted((key * 1e-6, valid)
                               for key, valid in raw_events[channel].items()
                               if phase(key * 1e-6, intervals) != "outage")
              for channel in CHANNEL_FILES}
    stamps = {channel: [stamp for stamp, _ in values]
              for channel, values in events.items()}
    counts: Counter = Counter()
    previous = None
    pending_recovery = False
    transitions = []
    with (directory / "imu_queue_input.csv").open(newline="", encoding="utf-8") as src, (
            directory / "gnss_state.csv").open("w", newline="", encoding="utf-8") as dst, (
            directory / "gnss_channel_status.csv").open("w", newline="", encoding="utf-8") as detail:
        writer = csv.writer(dst)
        detail_writer = csv.writer(detail)
        detail_writer.writerow(["stamp", "position_status", "hdt_status"])
        writer.writerow(["stamp", "state", "position_fresh", "hdt_fresh",
                         "position_age_s", "hdt_age_s"])
        for row in csv.DictReader(src):
            now = float(row["stamp"])
            ages = {}
            fresh = {}
            health = {}
            for channel, limit in ((POSITION, max_position_age_s), (HDT, max_hdt_age_s)):
                index = bisect_right(stamps[channel], now) - 1
                ages[channel] = now - stamps[channel][index] if index >= 0 else math.inf
                health[channel] = ("missing" if index < 0 or
                                   (use_age_for_health and ages[channel] >= limit - freshness_epsilon_s) else
                                   "invalid" if use_status_for_health and not events[channel][index][1] else "fresh")
                fresh[channel] = health[channel] == "fresh"
            if phase(now, intervals) == "outage":
                fresh = {POSITION: False, HDT: False}
                health = {POSITION: "missing", HDT: "missing"}
                state = "outage"
            elif all(fresh.values()):
                state = "recovered" if pending_recovery else "normal"
                pending_recovery = False
            elif any(fresh.values()):
                state = "degraded"
            else:
                state = "outage"
            if state == "outage":
                pending_recovery = True
            if state != previous:
                transitions.append({"stamp_s": now, "state": state})
            previous = state
            counts[state] += 1
            writer.writerow([f"{now:.9f}", state, int(fresh[POSITION]), int(fresh[HDT]),
                             ages[POSITION], ages[HDT]])
            detail_writer.writerow([f"{now:.9f}", health[POSITION], health[HDT]])
    return {"state_samples": dict(counts), "observed_transitions": transitions}


def prepare(log: Path, source_dir: Path, output_dir: Path,
            intervals: list[tuple[float, float]], max_position_age_s: float = 0.3,
             max_hdt_age_s: float = 0.3,
             freshness_epsilon_s: float = FRESHNESS_EPS_S,
             use_status_for_health: bool = True,
             use_age_for_health: bool = True) -> dict:
    intervals = validate_intervals(intervals)
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("Output directory must differ from source directory")
    for name in ("imu_queue_input.csv", "common_ahrs_roll_pitch.csv", *CHANNEL_FILES.values()):
        if not (source_dir / name).is_file():
            raise FileNotFoundError(source_dir / name)
    valid, bad, quality, raw_events = collect_quality(log)
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for channel, name in CHANNEL_FILES.items():
        stats[channel] = gate_csv(source_dir / name, output_dir / (
            "odom_queue_gps1_lever_arm_input.csv" if channel == POSITION else name),
            channel, valid[channel], bad[channel], intervals)
    for name in ("imu_queue_input.csv", "common_ahrs_roll_pitch.csv"):
        shutil.copyfile(source_dir / name, output_dir / name)
    shutil.copyfile(source_dir / "imu_queue_input.csv", output_dir / "lstm_imu_input.csv")
    timeline = write_state_timeline(output_dir, intervals, max_position_age_s,
                                     max_hdt_age_s, freshness_epsilon_s, raw_events,
                                     use_status_for_health, use_age_for_health)
    manifest = {
        "schema": "i02-gnss-gate-v1",
        "log": str(log.resolve()),
        "position_source": "GPS1_POS antenna ENU, no SBG EKF_QUAT or HDT lever-arm correction",
        "hdt_source": "GPS1_HDT only",
        "lstm_inference_input": "lstm_imu_input.csv: IMU only; no LSTM inference model connected at I02",
        "interval_semantics": "[start_s,end_s) sensor time; both GNSS channels blocked",
        "freshness_limits_s": {POSITION: max_position_age_s, HDT: max_hdt_age_s},
        "health_policy": "enabled raw-message age and invalid-arrival checks; channels independent",
        "health_status_file": "gnss_channel_status.csv",
        "freshness_epsilon_s": freshness_epsilon_s,
        "use_status_for_health": use_status_for_health,
        "use_age_for_health": use_age_for_health,
        "outages_s": [{"start": start, "end": end} for start, end in intervals],
        "raw_quality": quality,
        "drift_gate": stats,
        "state_timeline": timeline,
        "transitions": [event for start, end in intervals for event in (
            {"stamp_s": start, "state": "outage", "position_allowed": False, "hdt_allowed": False},
            {"stamp_s": end, "state": "recovered", "position_allowed": True, "hdt_allowed": True})],
    }
    (output_dir / "gnss_gate_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--outage", nargs=2, type=float, action="append", default=[],
                        metavar=("START_S", "END_S"))
    parser.add_argument("--max-position-age-s", type=float, default=0.3)
    parser.add_argument("--max-hdt-age-s", type=float, default=0.3)
    parser.add_argument("--freshness-epsilon-s", type=float, default=FRESHNESS_EPS_S)
    parser.add_argument("--use-status-for-health", type=int, choices=(0, 1), default=1)
    parser.add_argument("--use-age-for-health", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    result = prepare(args.log, args.source_dir, args.output_dir,
                     [tuple(pair) for pair in args.outage], args.max_position_age_s,
                      args.max_hdt_age_s, args.freshness_epsilon_s,
                      bool(args.use_status_for_health), bool(args.use_age_for_health))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
