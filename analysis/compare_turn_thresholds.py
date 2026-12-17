#!/usr/bin/env python3
"""Compare 2.5 and 3.0 deg/s turn thresholds on the cached GNSS course data."""

from __future__ import annotations

import csv
import math

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

import analyze_gnss_turns as base
from compare_turn_rules import HERE, classify, episodes, load_samples

THRESHOLDS = (2.5, 3.0)
WINDOW_S = 5.0
DWELL_S = 1.5
BRIDGE_S = 2.0
COLORS = {0: "#B4BEC5", 1: "#28658A", 2: "#DF7B22"}
T7_STRAIGHT_BAND_N_M = (300.0, 1000.0)


def t7_middle_mask(data: np.ndarray) -> np.ndarray:
    """Visual proxy for the long straight legs, excluding both U-turn areas."""
    north = base.EARTH_RADIUS_M * np.deg2rad(data[:, 3] - np.nanmin(data[:, 3]))
    lo, hi = T7_STRAIGHT_BAND_N_M
    return np.isfinite(north) & (north >= lo) & (north <= hi)


def percent(mask: np.ndarray, denominator: np.ndarray) -> float:
    return round(100 * np.count_nonzero(mask & denominator) / np.count_nonzero(denominator), 2)


def draw_route(ax, data: np.ndarray, labels: np.ndarray, title: str,
               show_t7_band: bool = False,
               split_transitions: bool = False) -> None:
    lat, lon = data[:, 3], data[:, 4]
    east = base.EARTH_RADIUS_M * math.cos(math.radians(np.nanmin(lat))) * np.deg2rad(lon-np.nanmin(lon))
    north = base.EARTH_RADIUS_M * np.deg2rad(lat-np.nanmin(lat))
    xy = np.column_stack((east, north))
    segments = np.stack((xy[:-1], xy[1:]), axis=1)
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    continuous = (np.isfinite(xy[:-1]).all(axis=1) & np.isfinite(xy[1:]).all(axis=1)
                  & (np.diff(data[:, 0]) <= base.MAX_SAMPLE_GAP_S) & (distance < 20))
    categories = np.where(labels[:-1] == labels[1:], labels[:-1], 0)
    for category in (0, 1, 2):
        mask = continuous & (categories == category)
        if split_transitions and category == 0:
            mask &= (labels[:-1] == 0) | (labels[1:] == 0)
        ax.add_collection(LineCollection(segments[mask], colors=COLORS[category],
                                         linewidths=2.8 if category == 2 else 1.5))
    if split_transitions:
        midpoint = (xy[:-1] + xy[1:]) / 2
        for first, second in ((1, 2), (2, 1)):
            mask = continuous & (labels[:-1] == first) & (labels[1:] == second)
            if np.any(mask):
                ax.add_collection(LineCollection(np.stack((xy[:-1][mask], midpoint[mask]), axis=1),
                                             colors=COLORS[first], linewidths=1.8))
                ax.add_collection(LineCollection(np.stack((midpoint[mask], xy[1:][mask]), axis=1),
                                             colors=COLORS[second], linewidths=2.8))
    ax.autoscale()
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.2, linestyle="--")
    ax.set_title(title, loc="left", fontsize=15)
    ax.set_xlabel("東方向距離 [m]")
    ax.set_ylabel("北方向距離 [m]")
    if show_t7_band:
        for limit in T7_STRAIGHT_BAND_N_M:
            ax.axhline(limit, color="#82909A", linestyle=":", linewidth=1)


def main() -> None:
    runs = load_samples()
    all_labels = {threshold: {run: classify(data, WINDOW_S, DWELL_S, BRIDGE_S,
                                            turn_degps=threshold)
                              for run, data in runs.items()}
                  for threshold in THRESHOLDS}
    t7 = runs["T7"]
    eligible_t7 = np.isfinite(t7[:, 5])
    middle = t7_middle_mask(t7)
    rows = []
    for threshold in THRESHOLDS:
        labels = all_labels[threshold]
        total = sum(np.isfinite(data[:, 5]).sum() for data in runs.values())
        straight = sum(np.count_nonzero(labels[run] == 1) for run in runs)
        turn = sum(np.count_nonzero(labels[run] == 2) for run in runs)
        t7_labels = labels["T7"]
        row = {
            "turn_threshold_degps": threshold,
            "all_straight_pct": round(100*straight/total, 2),
            "all_turn_pct": round(100*turn/total, 2),
            "all_hold_pct": round(100*(total-straight-turn)/total, 2),
            "T7_turn_pct": percent(t7_labels == 2, eligible_t7),
            "T7_turn_episodes": episodes(t7_labels, 2),
            "T7_straight_band_turn_pct": percent(t7_labels == 2, eligible_t7 & middle),
            "T7_straight_band_turn_episodes": episodes(np.where(middle, t7_labels, 0), 2),
            "T7_outside_band_turn_pct": percent(t7_labels == 2, eligible_t7 & ~middle),
            "T7_hold_pct": percent(t7_labels == 0, eligible_t7),
        }
        rows.append(row)
        print(row, flush=True)
    path = HERE / "gnss_turn_threshold_2p5_vs_3p0.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("T7 turn episodes (straight-band proxy: N=300..1000 m):", flush=True)
    for threshold in THRESHOLDS:
        labels = all_labels[threshold]["T7"]
        edges = np.diff(np.pad((labels == 2).astype(int), (1, 1)))
        for start, end_after in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            end = end_after - 1
            middle_episode = bool(np.mean(middle[start:end_after]) > .5)
            if not middle_episode:
                continue
            course = np.rad2deg(np.unwrap(np.deg2rad(t7[start:end_after, 2])))
            print(f"{threshold:.1f} {t7[start,0]:7.1f}-{t7[end,0]:7.1f}s "
                  f"duration={t7[end,0]-t7[start,0]:5.1f}s "
                  f"N={base.EARTH_RADIUS_M*np.deg2rad(t7[start,3]-np.nanmin(t7[:,3])):6.1f}m "
                  f"net_course_change={course[-1]-course[0]:6.1f}deg", flush=True)

    plot_runs = {run: (np.column_stack((data[:, 0]*1e6, data[:, 1:5])), data[:, 5])
                 for run, data in runs.items()}
    base.plot_route_candidates(
        plot_runs, labels_by_run=all_labels[3.0],
        title="GNSS航跡｜旋回閾値3.0°/s（その他の条件は従来どおり）",
        filename="gnss_turn_smoothed_candidate_routes_3p0deg.png",
        method_note="進行方向変化率を5秒中央値で平滑化\n"
                    "直進：<1.5°/s、旋回：≥3.0°/s\n"
                    "各状態は1.5秒継続、同じ状態間の\n"
                    "2秒以内の保留を接続\n"
                    "速度5 km/h未満は判定保留\n"
                    "EKF_QUATフラグは不使用",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 10))
    fig.suptitle("T7航跡｜旋回閾値2.5°/sと3.0°/sの比較", fontsize=18)
    for ax, threshold in zip(axes, THRESHOLDS):
        labels = all_labels[threshold]["T7"]
        title = (f"旋回 ≥{threshold:.1f}°/s｜直進帯の旋回判定 "
                 f"{percent(labels == 2, eligible_t7 & middle):.1f}%")
        draw_route(ax, t7, labels, title, show_t7_band=True)
    fig.legend(handles=[Line2D([], [], color=COLORS[state], linewidth=3, label=label)
                        for state, label in ((1, "直進"), (2, "旋回"), (0, "保留"))],
               loc="lower center", ncol=3, bbox_to_anchor=(.5, .005))
    fig.tight_layout(rect=(0, .055, 1, .97))
    fig.savefig(HERE / "T7_turn_threshold_2p5_vs_3p0.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
