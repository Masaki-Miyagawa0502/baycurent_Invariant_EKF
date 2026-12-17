#!/usr/bin/env python3
"""Explore offline acceleration/deceleration boundaries from GNSS ground speed.

This analysis deliberately ignores EKF_QUAT validity, as does the first-stage
straight/turn classification. It is descriptive; there are no throttle labels.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "gnss_course_rate_3s.csv"
ORDER = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9a", "T9b", "test1", "test2", "P1", "P2"]
MAX_GAP_S = 0.5
SPEED_MEDIAN_HALF_S = 0.5
SLOPE_HALF_S = 2.5

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False,
                     "axes.spines.right": False})


def load() -> dict[str, np.ndarray]:
    runs: dict[str, list[list[float]]] = {run: [] for run in ORDER}
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            runs[row["run"]].append([float(row["elapsed_s"]), float(row["gnss_speed_kmh"])])
    return {run: np.asarray(rows) for run, rows in runs.items()}


def segments(data: np.ndarray):
    breaks = np.flatnonzero(np.diff(data[:, 0]) > MAX_GAP_S) + 1
    for indices in np.split(np.arange(len(data)), breaks):
        if len(indices):
            yield indices


def with_gaps(time_s: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    breaks = np.flatnonzero(np.diff(time_s) > MAX_GAP_S) + 1
    if not len(breaks):
        return time_s / 60, values
    x = np.insert(time_s / 60, breaks, np.nan)
    y = np.insert(values, breaks, np.nan)
    return x, y


def speed_and_slope(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1 s median speed, then 5 s centered linear speed slope in m/s²."""
    speed = np.full(len(data), np.nan)
    slope = np.full(len(data), np.nan)
    for indices in segments(data):
        t, v = data[indices, 0], data[indices, 1]
        smoothed = np.empty(len(indices))
        for i, ti in enumerate(t):
            lo = np.searchsorted(t, ti - SPEED_MEDIAN_HALF_S)
            hi = np.searchsorted(t, ti + SPEED_MEDIAN_HALF_S, side="right")
            smoothed[i] = np.median(v[lo:hi])
        speed[indices] = smoothed
        for i, ti in enumerate(t):
            lo = np.searchsorted(t, ti - SLOPE_HALF_S)
            hi = np.searchsorted(t, ti + SLOPE_HALF_S, side="right")
            if hi - lo < 8 or t[hi - 1] - t[lo] < 3.5:
                continue
            tc = t[lo:hi] - np.mean(t[lo:hi])
            vc = smoothed[lo:hi] - np.mean(smoothed[lo:hi])
            slope[indices[i]] = np.dot(tc, vc) / np.dot(tc, tc) / 3.6
    return speed, slope


def provisional_labels(data: np.ndarray, smoothed_speed: np.ndarray, slope: np.ndarray,
                       threshold: float = 0.1, dwell_s: float = 2.0,
                       min_delta_kmh: float = 2.0) -> np.ndarray:
    """0 unclassified, 1 steady, 2 accelerating, 3 decelerating."""
    result = np.zeros(len(data), dtype=np.int8)
    for indices in segments(data):
        local_slope = slope[indices]
        result[indices[np.isfinite(local_slope)]] = 1
        for direction, code in ((1, 2), (-1, 3)):
            mask = np.isfinite(local_slope) & (direction * local_slope >= threshold)
            edges = np.diff(np.pad(mask.astype(int), (1, 1)))
            for start, after in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                if (data[indices[after - 1], 0] - data[indices[start], 0] < dwell_s
                    or direction * (smoothed_speed[indices[after - 1]]
                                    - smoothed_speed[indices[start]]) < min_delta_kmh):
                    continue
                result[indices[start:after]] = code
    return result


def causal_speed_median(data: np.ndarray, width_s: float = 1.0) -> np.ndarray:
    """Median GNSS speed using samples in [t-width_s, t] within each gap."""
    time = np.asarray(data[:, 0], dtype=float)
    raw_speed = np.asarray(data[:, 1], dtype=float)
    result = np.full(len(data), np.nan)
    for indices in segments(data):
        local_time = time[indices]
        local_speed = raw_speed[indices]
        for offset, stamp in enumerate(local_time):
            lo = np.searchsorted(local_time, stamp - width_s - 1e-9)
            result[indices[offset]] = np.median(local_speed[lo:offset + 1])
    return result


def causal_four_second_labels(data: np.ndarray, *, history_s: float = 4.0,
                              delta_threshold_kmh: float = 1.5,
                              dwell_s: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify speed change from past-only GNSS speed, without crossing gaps.

    Return codes 0=undetermined, 1=steady, 2=accelerating, 3=decelerating
    the signed speed difference, and causal one-second median speed. A confirmed
    two-second acceleration/deceleration episode is labeled from its first point
    for offline analysis; the episode gate is retrospective.
    """
    time = np.asarray(data[:, 0], dtype=float)
    speed = causal_speed_median(data)
    if np.any(np.diff(time) <= 0):
        raise ValueError("time must be strictly increasing")
    previous = np.searchsorted(time, time - history_s + 1e-8, side="right") - 1
    safe = np.maximum(previous, 0)
    valid = previous >= 0
    valid &= ((time - time[safe] >= history_s - .11) &
              (time - time[safe] <= history_s + .31))
    gap = np.r_[0, np.cumsum(np.diff(time) > MAX_GAP_S)]
    valid &= gap == gap[safe]
    delta = np.full(len(time), np.nan)
    delta[valid] = speed[valid] - speed[previous[valid]]
    result = np.zeros(len(time), dtype=np.int8)
    result[valid] = 1
    result[valid & (delta >= delta_threshold_kmh)] = 2
    result[valid & (delta <= -delta_threshold_kmh)] = 3
    breaks = np.r_[True, (np.diff(time) > MAX_GAP_S) | (result[1:] != result[:-1])]
    blocks = np.cumsum(breaks)
    for block in np.unique(blocks[np.isin(result, [2, 3])]):
        index = np.flatnonzero(blocks == block)
        if time[index[-1]] - time[index[0]] + .2 < dwell_s - 1e-6:
            result[index] = 1
    return result, delta, speed


def main() -> None:
    runs = load()
    computed = {run: speed_and_slope(data) for run, data in runs.items()}
    rows = []
    for run in ORDER:
        data = runs[run]
        smooth, slope = computed[run]
        for t, v, s, a in zip(data[:, 0], data[:, 1], smooth, slope):
            rows.append((run, round(t, 3), round(v, 3), round(s, 3),
                         "" if not np.isfinite(a) else round(a, 4)))
    with (HERE / "gnss_speed_slope_5s.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "elapsed_s", "gnss_speed_kmh", "smoothed_speed_kmh_1s", "speed_slope_mps2_5s"])
        writer.writerows(rows)

    print("Quantiles of absolute five-second slope, m/s^2")
    for run in ("T5", "T6", "T7", "T1", "T8", "test2"):
        data = runs[run]
        slope = computed[run][1]
        mask = np.isfinite(slope) & (data[:, 1] > 5)
        if run == "T5":
            mask &= (data[:, 0] >= 60) & (data[:, 1] >= 9) & (data[:, 1] <= 13)
        q = np.quantile(np.abs(slope[mask]), [.5, .9, .95, .99])
        print(run, "n", sum(mask), "p50/p90/p95/p99", np.round(q, 4))
    print("Threshold comparison (percent of speed>5 samples)")
    for threshold in (.06, .08, .10, .12, .15, .20):
        figures = []
        for run in ("T5", "T6", "T7", "T1", "T8"):
            data = runs[run]
            labels = provisional_labels(data, *computed[run], threshold)
            mask = data[:, 1] > 5
            figures.append((run, *(round(100 * np.mean(labels[mask] == code), 1) for code in (2, 3, 1))))
        print(threshold, figures)

    candidate_rows = []
    summary_rows = []
    candidate = {}
    names = {0: "undetermined", 1: "steady", 2: "accelerating", 3: "decelerating"}
    for run in ORDER:
        data = runs[run]
        smooth, slope = computed[run]
        labels = provisional_labels(data, smooth, slope)
        candidate[run] = labels
        usable = np.isfinite(slope)
        summary_rows.append({"run": run, "steady_pct": round(100*np.mean(labels[usable] == 1), 1),
                             "accelerating_pct": round(100*np.mean(labels[usable] == 2), 1),
                             "decelerating_pct": round(100*np.mean(labels[usable] == 3), 1),
                             "undetermined_points": int(np.count_nonzero(labels == 0))})
        for t, v, s, a, code in zip(data[:, 0], data[:, 1], smooth, slope, labels):
            candidate_rows.append((run, round(t, 3), round(v, 3), round(s, 3),
                                   "" if not np.isfinite(a) else round(a, 4), names[code]))
    with (HERE / "gnss_speed_change_candidate_labels.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "elapsed_s", "gnss_speed_kmh", "smoothed_speed_kmh_1s",
                         "speed_slope_mps2_5s", "speed_change_label"])
        writer.writerows(candidate_rows)
    with (HERE / "gnss_speed_change_candidate_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print("Provisional classes:")
    for row in summary_rows:
        print(row)

    fig2, axes2 = plt.subplots(4, 1, figsize=(16, 13), constrained_layout=True)
    fig2.suptitle("速度変化の仮分類｜変化率±0.10 m/s²・2秒以上・正味2 km/h以上", fontsize=18)
    colors = {1: "#316E9F", 2: "#D27A19", 3: "#7D51A0"}
    for ax, run in zip(axes2, ("T5", "T6", "T7", "test2")):
        data = runs[run]
        smooth = computed[run][0]
        labels = candidate[run]
        time, base_speed = with_gaps(data[:, 0], smooth)
        ax.plot(time, base_speed, color="#CED3D8", linewidth=2.1)
        for code, color in colors.items():
            chosen = np.where(labels == code, smooth, np.nan)
            _, chosen_with_gaps = with_gaps(data[:, 0], chosen)
            ax.plot(time, chosen_with_gaps, color=color, linewidth=1.65)
        ax.set_title(run, loc="left", fontsize=13)
        ax.set_ylabel("GNSS水平対地速度 [km/h]")
        ax.set_xlabel("経過時間 [分]")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
    from matplotlib.lines import Line2D
    fig2.legend(handles=[Line2D([], [], color=color, linewidth=2, label=label)
                         for color, label in ((colors[1], "一定速度候補"), (colors[2], "加速候補"),
                                              (colors[3], "減速候補"), ("#CED3D8", "窓端・記録ギャップ"))],
                loc="upper right", ncol=4, bbox_to_anchor=(.98, .99))
    fig2.savefig(HERE / "gnss_speed_change_candidate_focus.png", dpi=150)
    plt.close(fig2)

    fig_all, axes_all = plt.subplots(4, 4, figsize=(20, 16), constrained_layout=True)
    fig_all.suptitle("全走行の速度変化分類｜GNSS水平対地速度", fontsize=20)
    for ax, run in zip(axes_all.flat, ORDER):
        data = runs[run]
        smooth = computed[run][0]
        labels = candidate[run]
        time, base_speed = with_gaps(data[:, 0], smooth)
        ax.plot(time, base_speed, color="#CED3D8", linewidth=2.0)
        for code, color in colors.items():
            chosen = np.where(labels == code, smooth, np.nan)
            _, chosen_with_gaps = with_gaps(data[:, 0], chosen)
            ax.plot(time, chosen_with_gaps, color=color, linewidth=1.55)
        ax.set_title(run, loc="left", fontsize=14)
        ax.set_ylim(0, 70)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_xlim(left=0)
        ax.set_ylabel("速度 [km/h]")
        ax.set_xlabel("記録開始から [分]")
        ax.grid(alpha=.2)
    axes_all.flat[-2].axis("off")
    axes_all.flat[-2].legend(handles=[Line2D([], [], color=color, linewidth=2.6, label=label)
                                    for color, label in ((colors[1], "一定速度"),
                                                         (colors[2], "加速"),
                                                         (colors[3], "減速"),
                                                         ("#CED3D8", "窓端・判定不能"))],
                              loc="upper left", fontsize=14, frameon=False)
    axes_all.flat[-1].axis("off")
    axes_all.flat[-1].text(0, 1, "境界条件（仮）\n"
                              "速度変化率：±0.10 m/s²\n"
                              "2秒以上継続・正味2 km/h以上\n\n"
                              "速度：1秒幅の中央値\n"
                              "変化率：5秒窓の直線近似\n"
                              "EKF_QUATフラグ不使用\n"
                              "記録欠落をまたいで接続しない",
                              ha="left", va="top", fontsize=12, linespacing=1.7)
    fig_all.savefig(HERE / "gnss_speed_change_candidate_all_runs.png", dpi=150)
    plt.close(fig_all)

    fig, axes = plt.subplots(4, 4, figsize=(20, 16), constrained_layout=True)
    fig.suptitle("GNSS水平対地速度と5秒窓の速度変化率｜EKF_QUATフラグ不使用", fontsize=19)
    for ax, run in zip(axes.flat, ORDER):
        data = runs[run]
        smooth, slope = computed[run]
        time, raw_with_gaps = with_gaps(data[:, 0], data[:, 1])
        _, speed_with_gaps = with_gaps(data[:, 0], smooth)
        _, slope_with_gaps = with_gaps(data[:, 0], slope)
        ax.plot(time, raw_with_gaps, color="#C6CDD2", linewidth=.6)
        ax.plot(time, speed_with_gaps, color="#315F8B", linewidth=1.2)
        ax.set_title(run, loc="left")
        ax.set_ylabel("速度 [km/h]")
        ax.set_xlabel("経過時間 [分]")
        ax.set_ylim(0, 70)
        ax.grid(alpha=.2)
        other = ax.twinx()
        other.plot(time, slope_with_gaps, color="#C87923", linewidth=.9, alpha=.8)
        other.axhline(.1, color="#B24A3F", linestyle="--", linewidth=.8)
        other.axhline(-.1, color="#B24A3F", linestyle="--", linewidth=.8)
        other.axhline(0, color="#B8AFA8", linewidth=.5)
        other.set_ylim(-.8, .8)
        other.set_yticks([-.5, 0, .5])
        other.tick_params(labelsize=7, colors="#A45B20")
    for ax in axes.flat[len(ORDER):]:
        ax.axis("off")
    fig.savefig(HERE / "gnss_speed_slope_all_runs.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
