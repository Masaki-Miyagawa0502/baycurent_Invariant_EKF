#!/usr/bin/env python3
"""Apply the agreed 2026-10-15 A-N rules to 2026-11-03 GNSS routes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analyze_gnss_turns import EARTH_RADIUS_M, course_rate, load_velocity
from analyze_speed_change import provisional_labels, speed_and_slope
from classify_A_to_N import classify_run
from complete_straight_turn_labels import baseline_labels, complete_labels


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "HND-scripts_converter" / "json_20261103"
OUTPUT = HERE / "20261103_A_to_N"
RUNS = ("T1_1103", "T3_1103", "T5_1103")
PATTERNS = list("ABCDEFGHIJKLMN")
COLORS = dict(zip(PATTERNS, (
    "#2374AB", "#17A2A4", "#167A80", "#4B65BA", "#7F5AB6", "#A047A1",
    "#E0922E", "#DC5D39", "#B74343", "#8F3C73", "#82A53A", "#6B8A26",
    "#C04489", "#9A3A9A",
)))
COLORS[""] = "#B9C2C9"
DESCRIPTIONS = {
    "A": "低速直進", "B": "低速左旋回", "C": "低速右旋回",
    "D": "中速直進", "E": "中速左旋回", "F": "中速右旋回",
    "G": "停止→低速加速", "H": "低速→中速加速",
    "I": "中速→低速減速", "J": "低速→停止減速",
    "K": "左旋回・加速", "L": "左旋回・減速",
    "M": "右旋回・加速", "N": "右旋回・減速",
}
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white"})


def classify_one(run: str) -> pd.DataFrame:
    files = sorted(ROOT.glob(f"*_{run}/sbg_usb_dual-gnss.json"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one dual-GNSS JSON for {run}, got {len(files)}")
    raw = load_velocity(files[0])
    if len(raw) < 10:
        raise RuntimeError(f"Too few valid GNSS velocity samples for {run}")
    t = (raw[:, 0] - raw[0, 0]) * 1e-6
    rate = course_rate(raw)
    data = np.column_stack((t, raw[:, 1:], rate))
    motion, diagnostics = complete_labels(data, baseline_labels(data))
    smooth, slope = speed_and_slope(np.column_stack((t, raw[:, 1])))
    speed_change = provisional_labels(np.column_stack((t, raw[:, 1])), smooth, slope)
    changes = np.asarray([("undetermined", "steady", "accelerating", "decelerating")[int(v)]
                          for v in speed_change])
    frame = pd.DataFrame({
        "run": run, "device_timestamp_us": raw[:, 0].astype(np.int64),
        "elapsed_s": t, "gnss_speed_kmh": raw[:, 1],
        "smoothed_speed_kmh_1s": smooth, "gnss_course_deg": raw[:, 2],
        "latitude": raw[:, 3], "longitude": raw[:, 4],
        "course_rate_degps_3s": rate,
        "motion_label": np.asarray(("hold", "straight", "turn"))[motion],
        "speed_change_label": changes,
    })
    result = classify_run(frame)
    print(run, "GNSS samples", len(result), "classified", result["pattern_A_to_N"].ne("").sum(),
          "motion context", diagnostics, flush=True)
    return result


def colored_segments(ax, x: np.ndarray, y: np.ndarray, labels: np.ndarray,
                     continuous: np.ndarray, *, width: float = 2.5):
    xy = np.column_stack((x, y))
    full = np.stack((xy[:-1], xy[1:]), axis=1)
    middle = (xy[:-1] + xy[1:]) / 2
    ax.add_collection(LineCollection(full[continuous], colors=COLORS[""], linewidths=width,
                                     zorder=1))
    for key in PATTERNS:
        left, right = labels[:-1] == key, labels[1:] == key
        same = continuous & left & right
        outgoing = continuous & left & ~right
        incoming = continuous & ~left & right
        segments = []
        if same.any():
            segments.append(full[same])
        if outgoing.any():
            segments.append(np.stack((xy[:-1][outgoing], middle[outgoing]), axis=1))
        if incoming.any():
            segments.append(np.stack((middle[incoming], xy[1:][incoming]), axis=1))
        if segments:
            ax.add_collection(LineCollection(np.concatenate(segments), colors=COLORS[key],
                                             linewidths=width + .4, zorder=2))


def plot_one(frame: pd.DataFrame, run: str):
    t = frame["elapsed_s"].to_numpy(float)
    speed = frame["gnss_speed_kmh"].to_numpy(float)
    lat = frame["latitude"].to_numpy(float)
    lon = frame["longitude"].to_numpy(float)
    labels = frame["pattern_A_to_N"].fillna("").to_numpy(str)
    good = np.isfinite(lat) & np.isfinite(lon)
    east = EARTH_RADIUS_M * np.cos(np.deg2rad(np.nanmin(lat))) * np.deg2rad(lon - np.nanmin(lon))
    north = EARTH_RADIUS_M * np.deg2rad(lat - np.nanmin(lat))
    xy = np.column_stack((east, north))
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    continuous = (good[:-1] & good[1:] & (np.diff(t) > 0)
                  & (np.diff(t) <= .5) & (step < 20))
    speed_continuous = (np.diff(t) > 0) & (np.diff(t) <= .5)

    fig, (route, timeline) = plt.subplots(1, 2, figsize=(15, 7.7),
                                          gridspec_kw={"width_ratios": [1, 1.35]})
    fig.subplots_adjust(left=.07, right=.98, top=.87, bottom=.26, wspace=.22)
    colored_segments(route, east, north, labels, continuous)
    good_idx = np.flatnonzero(good)
    route.plot(east[good_idx[0]], north[good_idx[0]], marker="o", markersize=7,
               markerfacecolor="white", markeredgecolor="#192B3B", zorder=5)
    route.plot(east[good_idx[-1]], north[good_idx[-1]], marker="s", markersize=5,
               color="#192B3B", zorder=5)
    route.autoscale()
    route.margins(.07)
    route.set_aspect("equal", adjustable="box")
    route.set(xlabel="東方向距離 [m]", ylabel="北方向距離 [m]", title="航跡")
    colored_segments(timeline, t / 60, speed, labels, speed_continuous, width=2.1)
    timeline.autoscale()
    timeline.set_xlim(0, max(t) / 60)
    timeline.set_ylim(0, max(20, speed.max() * 1.08))
    timeline.set(xlabel="記録開始から [分]", ylabel="GNSS水平対地速度 [km/h]", title="速度時系列")
    for ax in (route, timeline):
        ax.grid(alpha=.2, linestyle="--")
    observed = [key for key in PATTERNS if (labels == key).any()]
    handles = [Line2D([], [], color=COLORS[key], linewidth=3,
                      label=f"{key} {DESCRIPTIONS[key]}") for key in observed]
    handles.append(Line2D([], [], color=COLORS[""], linewidth=3, label="未分類・5 km/h以下"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .095),
               ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f"{run}｜GNSS走行データのA～N分類", fontsize=17)
    fig.text(.07, .035, "既定のGNSS対地速度・進行方向によるオフライン分類。EKF_QUAT有効性は未適用。記録ギャップは接続しない。",
             fontsize=10, color="#4c5963")
    path = OUTPUT / f"{run}_A_to_N_route_speed.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(path, flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for run in RUNS:
        frame = classify_one(run)
        frames.append(frame)
        plot_one(frame, run)
    columns = ["run", "device_timestamp_us", "elapsed_s", "latitude", "longitude",
               "gnss_speed_kmh", "smoothed_speed_kmh_1s", "motion_label",
               "speed_change_label", "turn_direction", "pattern_A_to_N", "unclassified_reason"]
    pd.concat(frames, ignore_index=True)[columns].to_csv(
        OUTPUT / "20261103_A_to_N_labels.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
