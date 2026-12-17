#!/usr/bin/env python3
"""Assign every GNSS sample above 5 km/h to straight or turn.

The classification remains an offline, provisional movement label. Samples at
or below 5 km/h stay undecided. Missing time intervals have no samples and are
never drawn as connected trajectories.
"""

from __future__ import annotations

import csv
import math

import matplotlib.pyplot as plt
import numpy as np

import analyze_gnss_turns as base
from compare_turn_rules import HERE, classify, load_samples, require_net_turn_angle, smooth_magnitude
from compare_turn_thresholds import BRIDGE_S, DWELL_S, WINDOW_S, draw_route

SPEED_LIMIT_KMH = 5.0
STRAIGHT_RATE_DEGPS = base.STRAIGHT_DEGPS
TURN_RATE_DEGPS = 3.0
TURN_NET_DEG = 20.0


def high_speed_chunks(data: np.ndarray):
    high = np.isfinite(data[:, 1]) & (data[:, 1] > SPEED_LIMIT_KMH)
    broken = np.flatnonzero((np.diff(data[:, 0]) > base.MAX_SAMPLE_GAP_S)
                                | (~high[:-1]) | (~high[1:])) + 1
    for chunk in np.split(np.arange(len(data)), broken):
        if len(chunk) and high[chunk[0]]:
            yield chunk


def net_course_change(data: np.ndarray, indices: np.ndarray) -> float:
    if len(indices) < 2:
        return 0.0
    course = np.rad2deg(np.unwrap(np.deg2rad(data[indices, 2])))
    return float(course[-1] - course[0])


def split_between_states(magnitude: np.ndarray, left: int, right: int) -> np.ndarray:
    """One transition; choose its location from the local course-rate evidence."""
    rate = np.where(np.isfinite(magnitude), magnitude,
                    (STRAIGHT_RATE_DEGPS + TURN_RATE_DEGPS) / 2)
    straight_cost = np.maximum(rate - STRAIGHT_RATE_DEGPS, 0)
    turn_cost = np.maximum(TURN_RATE_DEGPS - rate, 0)
    left_cost = straight_cost if left == 1 else turn_cost
    right_cost = straight_cost if right == 1 else turn_cost
    cost = np.r_[0, np.cumsum(left_cost)] + np.r_[np.cumsum(right_cost[::-1])[::-1], 0]
    best = np.flatnonzero(np.isclose(cost, np.min(cost), atol=1e-8))
    boundary = int(best[np.argmin(np.abs(best - len(rate)/2))])
    result = np.full(len(rate), right, dtype=np.int8)
    result[:boundary] = left
    return result


def complete_labels(data: np.ndarray, baseline: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    labels = baseline.copy()
    high = np.isfinite(data[:, 1]) & (data[:, 1] > SPEED_LIMIT_KMH)
    labels[~high] = 0
    magnitude = smooth_magnitude(data, WINDOW_S)
    diagnostics = {"straight_gaps": 0, "turn_gaps": 0,
                   "transition_gaps": 0, "unanchored_chunks": 0,
                   "unanchored_using_neighbor": 0}
    for chunk in high_speed_chunks(data):
        sub = labels[chunk]
        if not np.any(sub):
            diagnostics["unanchored_chunks"] += 1
            anchors = np.flatnonzero(labels != 0)
            left_candidates = anchors[anchors < chunk[0]]
            right_candidates = anchors[anchors > chunk[-1]]
            left = int(left_candidates[-1]) if len(left_candidates) else None
            right = int(right_candidates[0]) if len(right_candidates) else None
            neighbors = []
            if left is not None:
                gap = data[chunk[0], 0] - data[left, 0]
                if gap <= 30:
                    neighbors.append((gap, int(labels[left])))
            if right is not None:
                gap = data[right, 0] - data[chunk[-1], 0]
                if gap <= 30:
                    neighbors.append((gap, int(labels[right])))
            if neighbors:
                diagnostics["unanchored_using_neighbor"] += 1
                choice = min(neighbors, key=lambda item: item[0])[1]
                labels[chunk] = choice
                continue
            local_rate = magnitude[chunk]
            finite = local_rate[np.isfinite(local_rate)]
            if len(finite):
                choice = 2 if np.median(finite) >= (STRAIGHT_RATE_DEGPS+TURN_RATE_DEGPS)/2 else 1
            else:
                slope = (abs(net_course_change(data, chunk)) /
                         max(data[chunk[-1], 0]-data[chunk[0], 0], .2))
                choice = 2 if slope >= (STRAIGHT_RATE_DEGPS+TURN_RATE_DEGPS)/2 else 1
            labels[chunk] = choice
            continue
        empty = sub == 0
        edges = np.diff(np.pad(empty.astype(int), (1, 1)))
        for start, end_after in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            part = chunk[start:end_after]
            left = int(sub[start-1]) if start else 0
            right = int(sub[end_after]) if end_after < len(chunk) else 0
            if left and right and left != right:
                diagnostics["transition_gaps"] += 1
                labels[part] = split_between_states(magnitude[part], left, right)
            elif left == 1 and right == 1:
                diagnostics["straight_gaps"] += 1
                labels[part] = 1
            elif left == 2 and right == 2:
                diagnostics["turn_gaps"] += 1
                labels[part] = 2
            else:
                labels[part] = left or right
    assert not np.any(high & (labels == 0))
    assert not np.any(~high & (labels != 0))
    return labels, diagnostics


def baseline_labels(data: np.ndarray) -> np.ndarray:
    labels = classify(data, WINDOW_S, DWELL_S, BRIDGE_S, turn_degps=TURN_RATE_DEGPS)
    return require_net_turn_angle(data, labels, TURN_NET_DEG)


def main() -> None:
    runs = load_samples()
    before = {run: baseline_labels(data) for run, data in runs.items()}
    after = {}
    rows = []
    sample_rows = []
    for run in base.ORDER:
        data = runs[run]
        labels, diagnostics = complete_labels(data, before[run])
        after[run] = labels
        high = data[:, 1] > SPEED_LIMIT_KMH
        n = np.count_nonzero(high)
        row = {
            "run": run,
            "speed_gt5_points": n,
            "before_straight_pct_of_speed_gt5": round(100*np.count_nonzero(before[run][high] == 1)/n, 2),
            "before_turn_pct_of_speed_gt5": round(100*np.count_nonzero(before[run][high] == 2)/n, 2),
            "before_hold_pct_of_speed_gt5": round(100*np.count_nonzero(before[run][high] == 0)/n, 2),
            "after_straight_pct_of_speed_gt5": round(100*np.count_nonzero(labels[high] == 1)/n, 2),
            "after_turn_pct_of_speed_gt5": round(100*np.count_nonzero(labels[high] == 2)/n, 2),
            "after_hold_pct_of_speed_gt5": round(100*np.count_nonzero(labels[high] == 0)/n, 2),
            **diagnostics,
        }
        rows.append(row)
        print(row, flush=True)
        for sample, initial, final in zip(data, before[run], labels):
            basis = ("speed_le_5_hold" if sample[1] <= SPEED_LIMIT_KMH else
                     "initial_candidate" if initial else "context_assignment")
            sample_rows.append({
                "run": run,
                "elapsed_s": round(float(sample[0]), 3),
                "gnss_speed_kmh": round(float(sample[1]), 3),
                "motion_label": ("hold" if final == 0 else "straight" if final == 1 else "turn"),
                "label_basis": basis,
            })
    with (HERE / "gnss_straight_turn_complete_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / "gnss_straight_turn_complete_labels.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sample_rows[0]))
        writer.writeheader()
        writer.writerows(sample_rows)

    plot_runs = {run: (np.column_stack((data[:, 0]*1e6, data[:, 1:5])), data[:, 5])
                 for run, data in runs.items()}
    base.plot_route_candidates(
        plot_runs, labels_by_run=after,
        title="GNSS航跡｜5 km/h超を直進・旋回に分類（暫定）",
        filename="gnss_complete_straight_turn_all_routes.png",
        method_note="直進追加条件は不使用\n"
                    "旋回コア：≥3°/sかつ正味≥20°\n"
                    "保留は前後状態と変化率で割当\n"
                    "速度5 km/h以下のみ保留\n"
                    "記録がない時間は航跡を接続しない\n"
                    "EKF_QUATフラグ不使用",
        complete_speed_kmh=SPEED_LIMIT_KMH,
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    fig.suptitle("T2航跡｜保留区間の割当前後", fontsize=18)
    draw_route(axes[0], runs["T2"], before["T2"], "割当前｜灰色は保留")
    draw_route(axes[1], runs["T2"], after["T2"],
               "割当後｜速度5 km/h以下だけ保留", split_transitions=True)
    for ax in axes:
        ax.set_xlim(150, 370)
        ax.set_ylim(100, 320)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(HERE / "T2_complete_turn_arc_before_after.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
