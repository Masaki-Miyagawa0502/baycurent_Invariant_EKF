#!/usr/bin/env python3
"""A-N labels from speed/acceleration rules and the supplied motion labels.

When ``imu_turn_4s_deg`` is supplied, the signed IMU integral sets left/right
direction. Without it, the historical GNSS-course direction is used.
The supplied ``motion_label`` sets straight/turn/hold in both cases.
By user decision, 'gentle turn' and 'weak acceleration/deceleration' impose no
additional magnitude threshold: all detected turns and speed changes qualify.
The speed bands and the G-J start/end transition conditions still apply.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
ORDER = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9a", "T9b", "test1", "test2", "P1", "P2"]
PATTERNS = list("ABCDEFGHIJKLMN")
MAX_GAP_S = 0.5
LOW_MIN, LOW_MAX = 5.0, 17.0
MEDIUM_MIN, MEDIUM_MAX = 30.0, 55.0
ADOPTED_BAND1_MAX = 30.0
TURN_DIRECTION_MIN_DEGPS = 0.5
TURN_DIRECTION_WINDOW_S = 5.0
EVENT_CONTEXT_S = 3.0

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False,
                     "axes.spines.right": False})


def continuous_groups(active: np.ndarray, time: np.ndarray):
    start = None
    for i in range(len(active) + 1):
        on = i < len(active) and active[i]
        gap = i > 0 and i < len(active) and time[i] - time[i - 1] > MAX_GAP_S
        if start is not None and (not on or gap):
            yield np.arange(start, i)
            start = None
        if on and start is None:
            start = i


def turn_direction(time: np.ndarray, rate: np.ndarray, course: np.ndarray,
                   turn: np.ndarray) -> np.ndarray:
    smoothed = np.full(len(time), np.nan)
    for chunk in continuous_groups(np.isfinite(rate), time):
        step = np.median(np.diff(time[chunk])) if len(chunk) > 1 else .2
        width = max(3, int(round(TURN_DIRECTION_WINDOW_S / step)) | 1)
        smoothed[chunk] = median_filter(rate[chunk], size=width, mode="nearest")
    direction = np.zeros(len(time), dtype=np.int8)
    direction[turn & (smoothed > TURN_DIRECTION_MIN_DEGPS)] = 1  # + course = clockwise/right
    direction[turn & (smoothed < -TURN_DIRECTION_MIN_DEGPS)] = -1
    for episode in continuous_groups(turn, time):
        known = episode[direction[episode] != 0]
        if len(known):
            missing = episode[direction[episode] == 0]
            for index in missing:
                direction[index] = direction[known[np.argmin(np.abs(time[known] - time[index]))]]
        else:
            unwrapped = np.rad2deg(np.unwrap(np.deg2rad(course[episode])))
            net = unwrapped[-1] - unwrapped[0] if len(episode) > 1 else 0.0
            if abs(net) >= 5:
                direction[episode] = 1 if net > 0 else -1
    return direction


def assign_straight_transitions(time: np.ndarray, speed: np.ndarray,
                                motion: np.ndarray, change: np.ndarray,
                                patterns: np.ndarray, reason: np.ndarray,
                                band1_max_kmh: float = LOW_MAX) -> None:
    chunk_id = np.cumsum(np.r_[0, np.diff(time) > MAX_GAP_S])
    for kind in ("accelerating", "decelerating"):
        for event in continuous_groups(change == kind, time):
            start, end = event[0], event[-1]
            same = chunk_id == chunk_id[start]
            before = np.flatnonzero(same & (time >= time[start] - EVENT_CONTEXT_S)
                                        & (time <= time[start]))
            after = np.flatnonzero(same & (time >= time[end])
                                       & (time <= time[end] + EVENT_CONTEXT_S))
            if kind == "accelerating":
                origin = float(np.min(speed[before]))
                destination = float(np.max(speed[after]))
            else:
                origin = float(np.max(speed[before]))
                destination = float(np.min(speed[after]))
            straight_points = event[motion[event] == "straight"]
            if not len(straight_points):
                continue
            if kind == "accelerating":
                if origin <= LOW_MIN and destination >= LOW_MIN:
                    if destination < MEDIUM_MIN:
                        patterns[straight_points] = "G"
                    else:
                        patterns[straight_points[speed[straight_points] < band1_max_kmh]] = "G"
                        patterns[straight_points[(speed[straight_points] >= band1_max_kmh)
                                                 & (speed[straight_points] < MEDIUM_MAX)]] = "H"
                elif LOW_MIN < origin < band1_max_kmh and destination >= MEDIUM_MIN:
                    patterns[straight_points[speed[straight_points] < MEDIUM_MAX]] = "H"
                reason[straight_points[patterns[straight_points] == "-"]] = "incomplete_straight_acceleration"
            else:
                if origin >= MEDIUM_MIN and destination <= LOW_MIN:
                    patterns[straight_points[(speed[straight_points] >= band1_max_kmh)
                                             & (speed[straight_points] < MEDIUM_MAX)]] = "I"
                    patterns[straight_points[speed[straight_points] < band1_max_kmh]] = "J"
                elif origin >= MEDIUM_MIN and LOW_MIN < destination < band1_max_kmh:
                    patterns[straight_points[speed[straight_points] < MEDIUM_MAX]] = "I"
                elif LOW_MIN < origin < band1_max_kmh and destination <= LOW_MIN:
                    patterns[straight_points] = "J"
                reason[straight_points[patterns[straight_points] == "-"]] = "incomplete_straight_deceleration"


def classify_run(data: pd.DataFrame, *, band1_max_kmh: float = LOW_MAX) -> pd.DataFrame:
    if not LOW_MIN < band1_max_kmh <= MEDIUM_MIN:
        raise ValueError("band1_max_kmh must be in (5, 30] km/h")
    data = data.sort_values("elapsed_s").copy()
    t = data["elapsed_s"].to_numpy(float)
    speed = data["smoothed_speed_kmh_1s"].to_numpy(float)
    motion = data["motion_label"].to_numpy(str)
    change = data["speed_change_label"].to_numpy(str)
    course = data["gnss_course_deg"].to_numpy(float)
    rate = data["course_rate_degps_3s"].to_numpy(float)
    turn = motion == "turn"
    if "imu_turn_4s_deg" in data.columns:
        # Body FRD +Z gyro rotation is clockwise/right.  The signed four-second
        # integral supplies direction for the adopted IMU turn rule.
        imu_turn = data["imu_turn_4s_deg"].to_numpy(float)
        direction = np.zeros(len(data), dtype=np.int8)
        direction[turn & (imu_turn > 0)] = 1
        direction[turn & (imu_turn < 0)] = -1
    else:
        direction = turn_direction(t, rate, course, turn)
    patterns = np.full(len(data), "-", dtype="<U1")
    reason = np.full(len(data), "", dtype="<U80")
    reason[motion == "hold"] = "speed_le_5_hold"
    reason[(motion != "hold") & (change == "undetermined")] = "speed_slope_unavailable"
    usable = np.isin(motion, ["straight", "turn"]) & (change != "undetermined")
    steady = usable & (change == "steady")
    low = (speed >= LOW_MIN) & (speed < band1_max_kmh)
    medium = (speed >= MEDIUM_MIN) & (speed < MEDIUM_MAX)
    patterns[steady & (motion == "straight") & low] = "A"
    patterns[steady & (motion == "straight") & medium] = "D"
    for band, left, right in ((low, "B", "C"), (medium, "E", "F")):
        patterns[steady & turn & band & (direction == -1)] = left
        patterns[steady & turn & band & (direction == 1)] = right
    for change_name, left, right in (("accelerating", "K", "M"),
                                     ("decelerating", "L", "N")):
        patterns[usable & turn & (change == change_name) & (direction == -1)] = left
        patterns[usable & turn & (change == change_name) & (direction == 1)] = right
    assign_straight_transitions(t, speed, motion, change, patterns, reason,
                                band1_max_kmh=band1_max_kmh)
    reason[(patterns == "-") & (reason == "") & steady] = "steady_speed_outside_bands_or_direction_unknown"
    reason[(patterns == "-") & (reason == "") & turn] = "turn_direction_unknown"
    reason[(patterns == "-") & (reason == "")] = "unclassified_transition"
    if "imu_turn_4s_deg" in data.columns:
        reason[(patterns == "-") & (motion != "hold") &
               ~np.isfinite(data["imu_turn_4s_deg"].to_numpy(float))] = "imu_window_unavailable"
    data["turn_direction"] = np.where(direction == -1, "left",
                                       np.where(direction == 1, "right", ""))
    data["pattern_A_to_N"] = np.where(patterns == "-", "", patterns)
    data["unclassified_reason"] = np.where(patterns == "-", reason, "")
    return data


def plot_coverage(summary: pd.DataFrame) -> None:
    matrix = summary.pivot(index="run", columns="pattern", values="approx_duration_min")
    matrix = matrix.reindex(index=ORDER, columns=PATTERNS).fillna(0)
    fig, ax = plt.subplots(figsize=(15, 10), constrained_layout=True)
    image = ax.imshow(matrix.to_numpy(), cmap="YlGnBu", aspect="auto",
                      norm=PowerNorm(gamma=.5, vmin=0, vmax=max(1, matrix.to_numpy().max())))
    ax.set_xticks(range(len(PATTERNS)), PATTERNS)
    ax.set_yticks(range(len(ORDER)), ORDER)
    ax.set_xlabel("運動パターン（暫定）")
    ax.set_ylabel("走行")
    ax.set_title("A～Nの走行別観測時間｜1セルの単位は分", fontsize=18)
    for row in range(len(ORDER)):
        for col in range(len(PATTERNS)):
            value = matrix.iat[row, col]
            if value >= .05:
                ax.text(col, row, f"{value:.1f}", ha="center", va="center",
                        color="white" if value > matrix.to_numpy().max() * .35 else "#293742",
                        fontsize=9)
    fig.colorbar(image, ax=ax, label="走行時間 [分]")
    fig.savefig(HERE / "pattern_A_to_N_duration_heatmap.png", dpi=150)
    plt.close(fig)


def main() -> None:
    course = pd.read_csv(HERE / "gnss_course_rate_3s.csv", encoding="utf-8-sig",
                         usecols=["run", "elapsed_s", "gnss_course_deg", "course_rate_degps_3s"])
    combined = pd.read_csv(HERE / "motion_speed_combined_labels.csv", encoding="utf-8-sig")
    data = combined.merge(course, on=["run", "elapsed_s"], how="outer",
                          indicator=True, validate="one_to_one")
    assert data["_merge"].eq("both").all(), data["_merge"].value_counts().to_dict()
    data = data.drop(columns="_merge")
    result = pd.concat([classify_run(data[data["run"] == run]) for run in ORDER],
                       ignore_index=True)
    selected = ["run", "elapsed_s", "gnss_speed_kmh", "smoothed_speed_kmh_1s",
                "motion_label", "speed_change_label", "turn_direction",
                "pattern_A_to_N", "unclassified_reason"]
    result[selected].to_csv(HERE / "pattern_A_to_N_labels.csv", index=False,
                            encoding="utf-8-sig")
    summary = (result[result["pattern_A_to_N"].ne("")]
               .groupby(["run", "pattern_A_to_N"], observed=True)
               .size().rename("points").reset_index()
               .rename(columns={"pattern_A_to_N": "pattern"}))
    summary["approx_duration_min"] = (summary["points"] / 300).round(2)
    summary = summary.drop(columns="points")
    summary.to_csv(HERE / "pattern_A_to_N_duration_by_run.csv", index=False,
                   encoding="utf-8-sig")
    plot_coverage(summary)
    print("points total", len(result), "classified", result["pattern_A_to_N"].ne("").sum())
    print("pattern counts", result["pattern_A_to_N"].value_counts().to_dict())
    print("unclassified reasons", result[result["pattern_A_to_N"].eq("")]["unclassified_reason"].value_counts().to_dict())
    print("training minutes")
    train = result[result["run"].isin(ORDER[:7])]
    print((train[train["pattern_A_to_N"].ne("")]
           .groupby("pattern_A_to_N").size() / 300).round(2).to_string())


if __name__ == "__main__":
    main()
