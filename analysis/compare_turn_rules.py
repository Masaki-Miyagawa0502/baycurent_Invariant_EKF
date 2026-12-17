#!/usr/bin/env python3
"""Compare temporal rules for straight/turn labels using cached GNSS course rates."""

from __future__ import annotations

from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, percentile_filter

import analyze_gnss_turns as base

HERE = Path(__file__).resolve().parent


def load_samples():
    groups = defaultdict(list)
    with (HERE / "gnss_course_rate_3s.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["run"]].append((
                float(row["elapsed_s"]), float(row["gnss_speed_kmh"]),
                float(row["gnss_course_deg"]),
                float(row["latitude"]) if row["latitude"] else math.nan,
                float(row["longitude"]) if row["longitude"] else math.nan,
                float(row["course_rate_degps_3s"]) if row["course_rate_degps_3s"] else math.nan,
            ))
    return {run: np.asarray(rows) for run, rows in groups.items()}


def eligible_chunks(data: np.ndarray):
    valid = np.isfinite(data[:, 5])
    separated = np.flatnonzero((np.diff(data[:, 0]) > base.MAX_SAMPLE_GAP_S)
                                | (~valid[:-1]) | (~valid[1:])) + 1
    for chunk in np.split(np.arange(len(data)), separated):
        if len(chunk) and valid[chunk[0]]:
            yield chunk


def smooth_magnitude(data: np.ndarray, window_s: float) -> np.ndarray:
    result = np.full(len(data), np.nan)
    for chunk in eligible_chunks(data):
        if window_s <= 0:
            result[chunk] = np.abs(data[chunk, 5])
            continue
        intervals = np.diff(data[chunk, 0])
        step = float(np.median(intervals)) if len(intervals) else .2
        width = max(3, int(round(window_s/step)) | 1)
        result[chunk] = median_filter(np.abs(data[chunk, 5]), size=width, mode="nearest")
    return result


def course_spread(data: np.ndarray, window_s: float) -> np.ndarray:
    """Robust 10th-to-90th-percentile course span, within valid GNSS chunks."""
    result = np.full(len(data), np.nan)
    for chunk in eligible_chunks(data):
        intervals = np.diff(data[chunk, 0])
        step = float(np.median(intervals)) if len(intervals) else .2
        width = max(3, int(round(window_s / step)) | 1)
        course = np.rad2deg(np.unwrap(np.deg2rad(data[chunk, 2])))
        high = percentile_filter(course, 90, size=width, mode="nearest")
        low = percentile_filter(course, 10, size=width, mode="nearest")
        result[chunk] = high - low
    return result


def sustained(data: np.ndarray, candidate: np.ndarray, duration_s: float) -> np.ndarray:
    result = np.zeros(len(data), dtype=bool)
    for chunk in eligible_chunks(data):
        sub = candidate[chunk]
        edges = np.diff(np.pad(sub.astype(int), (1, 1)))
        for start, end_after in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            end = end_after-1
            if data[chunk[end], 0]-data[chunk[start], 0] >= duration_s:
                result[chunk[start:end+1]] = True
    return result


def fill_short_gaps(labels: np.ndarray, data: np.ndarray, max_gap_s: float):
    labels = labels.copy()
    for chunk in eligible_chunks(data):
        sub = labels[chunk]
        empty = sub == 0
        edges = np.diff(np.pad(empty.astype(int), (1, 1)))
        for start, end_after in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            end = end_after-1
            if start == 0 or end == len(chunk)-1:
                continue
            left, right = sub[start-1], sub[end+1]
            if left and left == right and data[chunk[end+1], 0]-data[chunk[start-1], 0] <= max_gap_s:
                labels[chunk[start:end+1]] = left
    return labels


def classify(data: np.ndarray, window_s: float, dwell_s: float, bridge_s: float,
             turn_degps: float | None = None,
             straight_spread_deg: float | None = None,
             straight_spread_window_s: float = 10.0) -> np.ndarray:
    magnitude = smooth_magnitude(data, window_s)
    finite = np.isfinite(magnitude)
    turn_threshold = base.TURN_DEGPS if turn_degps is None else turn_degps
    straight_candidate = finite & (magnitude < base.STRAIGHT_DEGPS)
    if straight_spread_deg is not None:
        spread = course_spread(data, straight_spread_window_s)
        straight_candidate &= np.isfinite(spread) & (spread <= straight_spread_deg)
    straight = sustained(data, straight_candidate, dwell_s)
    turn = sustained(data, finite & (magnitude >= turn_threshold), dwell_s)
    labels = straight.astype(np.int8) + turn.astype(np.int8)*2
    if bridge_s:
        labels = fill_short_gaps(labels, data, bridge_s)
    return labels


def require_net_turn_angle(data: np.ndarray, labels: np.ndarray,
                           min_angle_deg: float) -> np.ndarray:
    """Keep a turn episode only when its unwrapped course changes enough overall.

    A rejected turn becomes undecided, not straight: a small net angle may
    also be a deliberate S-turn, and the course alone cannot establish intent.
    """
    result = labels.copy()
    for chunk in eligible_chunks(data):
        turn = labels[chunk] == 2
        edges = np.diff(np.pad(turn.astype(int), (1, 1)))
        for start, end_after in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            episode = chunk[start:end_after]
            course = np.rad2deg(np.unwrap(np.deg2rad(data[episode, 2])))
            if len(course) < 2 or abs(course[-1] - course[0]) < min_angle_deg:
                result[episode] = 0
    return result


def episodes(labels: np.ndarray, value: int) -> int:
    return int(np.count_nonzero(np.diff(np.pad((labels == value).astype(int), (1, 0))) == 1))


def main() -> None:
    runs = load_samples()
    variants = [
        ("1.5s_raw", 0, 1.5, 0),
        ("1.0s_raw", 0, 1.0, 0),
        ("median3_dwell1.5", 3, 1.5, 0),
        ("median5_dwell1.5", 5, 1.5, 0),
        ("median3_dwell1.5_bridge2", 3, 1.5, 2),
        ("median5_dwell1.5_bridge2", 5, 1.5, 2),
        ("median5_dwell2_bridge3", 5, 2, 3),
    ]
    rows = []
    for name, window, dwell, bridge in variants:
        total = straight = turn = 0
        detail = {}
        for run in base.ORDER:
            data = runs[run]
            labels = classify(data, window, dwell, bridge)
            valid = np.isfinite(data[:, 5])
            total += int(valid.sum())
            straight += int(np.count_nonzero(labels[valid] == 1))
            turn += int(np.count_nonzero(labels[valid] == 2))
            detail[run] = (100*np.mean(labels[valid] == 1),
                           100*np.mean(labels[valid] == 2),
                           episodes(labels, 1), episodes(labels, 2))
        row = {
            "rule": name, "median_window_s": window, "min_dwell_s": dwell, "bridge_gap_s": bridge,
            "straight_pct": round(100*straight/total, 2),
            "turn_pct": round(100*turn/total, 2),
            "hold_pct": round(100*(total-straight-turn)/total, 2),
            "T5_turn_pct": round(detail["T5"][1], 2),
            "T6_straight_pct": round(detail["T6"][0], 2),
            "T6_straight_episodes": detail["T6"][2],
            "T7_turn_pct": round(detail["T7"][1], 2),
            "T7_turn_episodes": detail["T7"][3],
        }
        rows.append(row)
        print(row, flush=True)
    with (HERE / "gnss_turn_rule_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selected_labels = {run: classify(data, 5, 1.5, 2) for run, data in runs.items()}
    plot_runs = {
        run: (np.column_stack((data[:, 0]*1e6, data[:, 1:5])), data[:, 5])
        for run, data in runs.items()
    }
    base.plot_route_candidates(
        plot_runs, labels_by_run=selected_labels,
        title="GNSS航跡｜5秒中央値＋1.5秒継続＋短い保留を接続",
        filename="gnss_turn_smoothed_candidate_routes.png",
        method_note="進行方向変化率を5秒中央値で平滑化\n"
                    "直進：<1.5°/s、旋回：≥2.5°/s\n"
                    "各状態は1.5秒継続、同じ状態間の\n"
                    "2秒以内の保留を接続\n"
                    "速度5 km/h未満は判定保留\n"
                    "EKF_QUATフラグは不使用",
    )


if __name__ == "__main__":
    main()
