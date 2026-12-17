#!/usr/bin/env python3
"""Examine straight/turn boundaries from dual-GNSS ground-track course.

EKF_QUAT flags are deliberately not used. Course is atan2(GNSS ve, GNSS vn),
and a centred 3 s line fit gives the course-change rate. Values below 5 km/h
are withheld because the course becomes unstable near a stop.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "online"))
from records_stream import iter_records as relevant_records  # noqa: E402

SOURCE = ROOT / "datas" / "HND-scripts_converter" / "json_20261015"
ORDER = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9a", "T9b", "test1", "test2", "P1", "P2"]
MIN_COURSE_SPEED_KMH = 5.0
WINDOW_HALF_S = 1.5
MAX_SAMPLE_GAP_S = 0.5
STRAIGHT_DEGPS = 1.5
TURN_DEGPS = 2.5
MIN_STATE_DURATION_S = 1.0
EARTH_RADIUS_M = 6_371_000.0

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False,
                     "axes.spines.right": False})


def load_velocity(path: Path) -> np.ndarray:
    points = []
    positions = {}
    previous_raw = {}
    wraps = {}
    for record in relevant_records(path):
        kind = record["kind"]
        if kind not in ("gps_velocity", "gps_position"):
            continue
        values = record["values"]
        raw = values.get("device_timestamp_us")
        if not isinstance(raw, int):
            continue
        if kind in previous_raw and previous_raw[kind] - raw > 2**31:
            wraps[kind] = wraps.get(kind, 0) + 1
        previous_raw[kind] = raw
        stamp = raw + wraps.get(kind, 0) * 2**32
        status = values.get("status")
        if kind == "gps_position":
            lat, lon = values.get("latitude"), values.get("longitude")
            if (values.get("decoded") is not False and isinstance(status, int)
                    and status & 0x3F == 0 and ((status >> 6) & 0x3F) != 0
                    and isinstance(lat, (int, float)) and isinstance(lon, (int, float))
                    and math.isfinite(lat) and math.isfinite(lon)
                    and -90 <= lat <= 90 and -180 <= lon <= 180
                    and (lat != 0 or lon != 0)):
                positions[stamp] = (lat, lon)
            continue
        vn, ve = values.get("vn"), values.get("ve")
        if (values.get("decoded") is False or not isinstance(status, int)
                or status & 0x3F or not isinstance(vn, (int, float))
                or not isinstance(ve, (int, float))
                or not math.isfinite(vn) or not math.isfinite(ve)):
            continue
        speed = math.hypot(vn, ve) * 3.6
        if speed <= 120:
            points.append((stamp, speed, math.degrees(math.atan2(ve, vn))))
    position_times = np.asarray(sorted(positions), dtype=np.int64)
    matched = []
    for stamp, speed, course in points:
        insertion = int(np.searchsorted(position_times, stamp))
        nearby = position_times[max(0, insertion-1):min(len(position_times), insertion+1)]
        if len(nearby):
            nearest = min(nearby, key=lambda t: abs(int(t)-stamp))
            lat, lon = positions[int(nearest)] if abs(int(nearest)-stamp) <= 100_000 else (math.nan, math.nan)
        else:
            lat = lon = math.nan
        matched.append((stamp, speed, course, lat, lon))
    return np.asarray(matched, dtype=float).reshape(-1, 5)


def course_rate(data: np.ndarray) -> np.ndarray:
    """Centred linear course slope, resetting at gaps and low speed."""
    n = len(data)
    result = np.full(n, np.nan)
    if n == 0:
        return result
    time_s = (data[:, 0] - data[0, 0]) / 1e6
    eligible = data[:, 1] >= MIN_COURSE_SPEED_KMH
    breaks = np.flatnonzero((np.diff(time_s) > MAX_SAMPLE_GAP_S)
                             | (~eligible[:-1]) | (~eligible[1:])) + 1
    for indices in np.split(np.arange(n), breaks):
        if len(indices) < 5 or not eligible[indices[0]]:
            continue
        t = time_s[indices]
        course = np.rad2deg(np.unwrap(np.deg2rad(data[indices, 2])))
        for local, global_index in enumerate(indices):
            lo = int(np.searchsorted(t, t[local] - WINDOW_HALF_S))
            hi = int(np.searchsorted(t, t[local] + WINDOW_HALF_S, side="right"))
            if hi - lo < 5 or t[hi-1] - t[lo] < 2.0:
                continue
            centered_t = t[lo:hi] - np.mean(t[lo:hi])
            centered_c = course[lo:hi] - np.mean(course[lo:hi])
            result[global_index] = np.dot(centered_t, centered_c) / np.dot(centered_t, centered_t)
    return result


def quantiles(values: np.ndarray) -> str:
    values = np.abs(values[np.isfinite(values)])
    if not len(values):
        return "no samples"
    q = np.quantile(values, [.5, .9, .95, .99])
    return f"n={len(values):5d}  p50={q[0]:5.2f} p90={q[1]:5.2f} p95={q[2]:5.2f} p99={q[3]:5.2f} °/s"


def sustained_state(data: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    time_s = (data[:, 0] - data[0, 0]) / 1e6
    result = np.zeros(len(data), dtype=bool)
    start = None
    for index in range(len(data)+1):
        active = index < len(data) and candidate[index]
        separated = (index > 0 and index < len(data) and
                     time_s[index]-time_s[index-1] > MAX_SAMPLE_GAP_S)
        if start is not None and (not active or separated):
            end = index-1
            if time_s[end]-time_s[start] >= MIN_STATE_DURATION_S:
                result[start:end+1] = True
            start = None
        if active and start is None:
            start = index
    return result


def movement_masks(data: np.ndarray, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(rate)
    straight = sustained_state(data, valid & (np.abs(rate) < STRAIGHT_DEGPS))
    turn = sustained_state(data, valid & (np.abs(rate) >= TURN_DEGPS))
    return straight, turn


def plot_route_candidates(runs: dict[str, tuple[np.ndarray, np.ndarray]],
                          labels_by_run: dict[str, np.ndarray] | None = None,
                          title: str | None = None,
                          filename: str | None = None,
                          method_note: str | None = None,
                          complete_speed_kmh: float | None = None) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(20, 20), constrained_layout=True)
    fig.suptitle(title or f"GNSS航跡｜直進・旋回の仮境界（各状態{MIN_STATE_DURATION_S:.1f}秒継続）", fontsize=20)
    fig.supxlabel("各走行の西端からの東方向距離 [m]", fontsize=12)
    fig.supylabel("各走行の南端からの北方向距離 [m]", fontsize=12)
    for ax, run in zip(axes.flat, ORDER):
        data, rate = runs[run]
        eligible = (np.isfinite(rate) if complete_speed_kmh is None
                    else data[:, 1] > complete_speed_kmh)
        if labels_by_run is None:
            straight, turn = movement_masks(data, rate)
        else:
            labels = labels_by_run[run]
            straight, turn = labels == 1, labels == 2
        good = np.isfinite(data[:, 3]) & np.isfinite(data[:, 4])
        origin_lat = np.nanmin(data[:, 3])
        origin_lon = np.nanmin(data[:, 4])
        east = EARTH_RADIUS_M*math.cos(math.radians(origin_lat))*np.deg2rad(data[:, 4]-origin_lon)
        north = EARTH_RADIUS_M*np.deg2rad(data[:, 3]-origin_lat)
        xy = np.column_stack((east, north))
        dt = np.diff(data[:, 0])/1e6
        distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        continuous = good[:-1] & good[1:] & (dt > 0) & (dt <= MAX_SAMPLE_GAP_S) & (distance < 20)
        segments = np.stack((xy[:-1], xy[1:]), axis=1)
        same_turn = continuous & turn[:-1] & turn[1:]
        same_straight = continuous & straight[:-1] & straight[1:]
        if complete_speed_kmh is None:
            gray = continuous & ~(same_turn | same_straight)
        else:
            gray = continuous & ~((straight[:-1] | turn[:-1])
                                  & (straight[1:] | turn[1:]))
        categories = [
            (same_turn, "#DF7B22", 2.4),
            (same_straight, "#28658A", 1.7),
            (gray, "#C1C9CE", 1.0),
        ]
        for mask, color, width in categories:
            if np.any(mask):
                ax.add_collection(LineCollection(segments[mask], colors=color, linewidths=width))
        if complete_speed_kmh is not None:
            midpoint = (xy[:-1] + xy[1:]) / 2
            for first, second, color_first, color_second in (
                (straight, turn, "#28658A", "#DF7B22"),
                (turn, straight, "#DF7B22", "#28658A"),
            ):
                mask = continuous & first[:-1] & second[1:]
                if np.any(mask):
                    ax.add_collection(LineCollection(np.stack((xy[:-1][mask], midpoint[mask]), axis=1),
                                                 colors=color_first, linewidths=1.7))
                    ax.add_collection(LineCollection(np.stack((midpoint[mask], xy[1:][mask]), axis=1),
                                                 colors=color_second, linewidths=2.4))
        ax.autoscale()
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.2, linestyle="--")
        ax.set_title(f"{run}  直進{100*np.mean(straight[eligible]):.0f}% / 旋回{100*np.mean(turn[eligible]):.0f}%",
                     loc="left", fontsize=11)
        ax.tick_params(labelsize=8)
    for ax in axes.flat[len(ORDER):]:
        ax.axis("off")
    axes.flat[-1].legend(handles=[
        Line2D([], [], color="#28658A", linewidth=2, label="直進候補"),
        Line2D([], [], color="#DF7B22", linewidth=3, label="旋回候補"),
        Line2D([], [], color="#C1C9CE", linewidth=2, label="判定保留"),
    ], loc="upper left", bbox_to_anchor=(0, 1), fontsize=13, frameon=False)
    note = method_note or ("直進：<1.5°/s、旋回：≥2.5°/s\n"
                           f"各状態には{MIN_STATE_DURATION_S:.1f}秒以上の継続を要求\n"
                           "速度5 km/h未満は判定保留\nEKF_QUATフラグは不使用\n割合の分母は判定可能な点")
    axes.flat[-1].text(0, .25, note,
                       transform=axes.flat[-1].transAxes, fontsize=12, linespacing=1.8)
    if filename is None:
        fig.savefig(HERE / f"gnss_turn_candidate_routes_{MIN_STATE_DURATION_S:.1f}s.png", dpi=150)
        fig.savefig(HERE / "gnss_turn_candidate_routes.png", dpi=150)
    else:
        fig.savefig(HERE / filename, dpi=150)
    plt.close(fig)


def main() -> None:
    runs = {}
    with (HERE / "gnss_course_rate_3s.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "elapsed_s", "gnss_speed_kmh", "gnss_course_deg", "course_rate_degps_3s", "latitude", "longitude"))
        for folder in sorted(SOURCE.iterdir()):
            path = folder / "sbg_usb_dual-gnss.json"
            if not path.exists():
                continue
            run = folder.name.rsplit("_", 1)[-1]
            data = load_velocity(path)
            rate = course_rate(data)
            runs[run] = (data, rate)
            t0 = data[0, 0] if len(data) else 0
            for row, value in zip(data, rate):
                writer.writerow((run, round((row[0]-t0)/1e6, 3), round(row[1], 3),
                                 round(row[2], 3), "" if not np.isfinite(value) else round(value, 4),
                                 "" if not np.isfinite(row[3]) else row[3],
                                 "" if not np.isfinite(row[4]) else row[4]))
            straight, turn = movement_masks(data, rate)
            valid = np.isfinite(rate)
            print(run, quantiles(rate),
                  f"straight={100*np.mean(straight[valid]):.1f}% turn={100*np.mean(turn[valid]):.1f}%", flush=True)

    fig, axes = plt.subplots(4, 4, figsize=(20, 16), constrained_layout=True)
    fig.suptitle("GNSS航跡の進行方向変化率｜仮境界1.5・2.5°/s｜EKF_QUATフラグ不使用", fontsize=20)
    for ax, run in zip(axes.flat, ORDER):
        data, rate = runs[run]
        t = (data[:, 0]-data[0, 0])/60e6
        ax.plot(t, np.abs(rate), color="#315E80", linewidth=1.2)
        ax.axhline(STRAIGHT_DEGPS, color="#28658A", linewidth=1.0, linestyle="--")
        ax.axhline(TURN_DEGPS, color="#D47027", linewidth=1.0, linestyle="--")
        ax.set_title(run, loc="left", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 22)
        ax.grid(alpha=.2)
        ax.set_xlabel("記録開始から [分]")
        ax.set_ylabel("|進行方向変化率| [°/s]")
    for ax in axes.flat[len(ORDER):]:
        ax.axis("off")
    axes.flat[-1].text(0, 1, "GNSS北・東速度から進行方向を計算\n前後1.5秒で直線近似\n青破線：直進候補 <1.5°/s\n橙破線：旋回候補 ≥2.5°/s\n中間は保留、各状態は1.0秒継続\n5 km/h未満・データ欠落時は空白\nT5：ほぼ直線、T6：小さな八の字",
                       ha="left", va="top", fontsize=13, linespacing=1.8)
    fig.savefig(HERE / "gnss_course_rate_3s.png", dpi=150)
    plt.close(fig)
    plot_route_candidates(runs)


if __name__ == "__main__":
    main()
