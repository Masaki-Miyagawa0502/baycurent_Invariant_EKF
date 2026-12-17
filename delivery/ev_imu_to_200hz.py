#!/usr/bin/env python3
"""Aggregate EV IMU samples into a device-clock-aligned 200 Hz series.

The EV USB timestamp has only millisecond resolution. The script does not
invent 1920 Hz sub-millisecond timestamps or assume that the nominal setting
equals the observed packet rate. Each row is the arithmetic mean of all
source samples in the preceding 5 ms interval, timestamped at its end.
Axes remain in the EV sensor frame and are not ready for InEKF propagation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

AXES = ("gx", "gy", "gz", "ax", "ay", "az")
RATES = {200: 5}
FIELDS = ("seq", "stamp_s", "window_start_s", "window_end_s", "sample_count",
          "gx_deg_s", "gy_deg_s", "gz_deg_s", "ax_mps2", "ay_mps2", "az_mps2")


def iter_records(path: Path):
    """Stream HND records JSON without loading the full drive into memory."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buffer = ""
        while '"records"' not in buffer:
            part = stream.read(262144)
            if not part or len(buffer) > 8 * 1024 * 1024:
                raise ValueError("top-level records array not found")
            buffer += part
        start = buffer.index('"records"') + len('"records"')
        while "[" not in buffer[start:]:
            part = stream.read(262144)
            if not part:
                raise ValueError("top-level records array not found")
            buffer += part
        position = buffer.index("[", start) + 1
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position == len(buffer):
                part = stream.read(262144)
                if not part:
                    raise ValueError("truncated records array")
                buffer, position = part, 0
                continue
            if buffer[position] == "]":
                return
            try:
                record, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as exc:
                part = stream.read(262144)
                if not part or len(buffer) - position > 8 * 1024 * 1024:
                    raise ValueError("malformed EV record") from exc
                buffer, position = buffer[position:] + part, 0
                continue
            if not isinstance(record, dict):
                raise ValueError("EV record must be an object")
            yield record
            position = end
            if position >= 262144:
                buffer, position = buffer[position:], 0


class WindowWriter:
    def __init__(self, path: Path, period_ms: int):
        self.period_ms = period_ms
        self.stream = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(FIELDS)
        self.first_bin = None
        self.first_partial = False
        self.current_bin = None
        self.sums = [0.0] * len(AXES)
        self.samples = 0
        self.rows = 0
        self.dropped_first = 0
        self.dropped_last = 0
        self.empty_bins = 0
        self.bin_sizes = Counter()
        self.first_output_ms = None
        self.last_output_ms = None

    def add(self, stamp_ms: int, axes: tuple[float, ...]):
        start = (stamp_ms // self.period_ms) * self.period_ms
        if self.current_bin is None:
            self.current_bin = self.first_bin = start
            self.first_partial = stamp_ms != start
        if start != self.current_bin:
            if start < self.current_bin:
                raise ValueError("EV IMU timestamps move backward")
            # The first bin starts before the first observed sample and is partial.
            if self.current_bin == self.first_bin and self.first_partial:
                self.dropped_first = self.samples
            else:
                self._write_bin()
            self.empty_bins += (start - self.current_bin) // self.period_ms - 1
            self.current_bin = start
            self.sums = [0.0] * len(AXES)
            self.samples = 0
        self.samples += 1
        for index, value in enumerate(axes):
            self.sums[index] += value

    def _write_bin(self):
        if self.samples == 0:
            return
        end = self.current_bin + self.period_ms
        self.writer.writerow((self.rows, f"{end / 1000:.6f}",
                              f"{self.current_bin / 1000:.6f}", f"{end / 1000:.6f}",
                              self.samples, *(f"{value / self.samples:.17g}"
                                              for value in self.sums)))
        self.rows += 1
        self.bin_sizes[self.samples] += 1
        if self.first_output_ms is None:
            self.first_output_ms = end
        self.last_output_ms = end

    def finish(self) -> dict:
        # The last bin is incomplete because no following bin has been observed.
        self.dropped_last = self.samples
        self.stream.close()
        if not self.rows:
            raise ValueError("No complete EV IMU aggregation window")
        return {"rate_hz": 1000 // self.period_ms, "window_ms": self.period_ms,
                "rows": self.rows, "first_stamp_s": self.first_output_ms / 1000,
                "last_stamp_s": self.last_output_ms / 1000,
                "samples_per_window": dict(sorted(self.bin_sizes.items())),
                "dropped_initial_partial_bin": self.dropped_first,
                "dropped_final_partial_bin": self.dropped_last,
                "empty_windows": self.empty_bins}


def decimate(source: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    writers = {rate: WindowWriter(output_dir / f"ev_imu_{rate}hz_sensor.csv", period)
               for rate, period in RATES.items()}
    count = repeated_ms = exact_duplicate = 0
    first_ms = last_ms = None
    previous_axes = None
    for record in iter_records(source):
        if record.get("kind") != "imu":
            continue
        values = record.get("values", {})
        stamp = values.get("device_timestamp_ms")
        if not isinstance(stamp, int) or stamp < 0:
            raise ValueError("Invalid EV IMU device_timestamp_ms")
        axes = tuple(values.get(axis) for axis in AXES)
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and math.isfinite(value) for value in axes):
            raise ValueError("Nonfinite or missing EV IMU axis")
        if last_ms is not None:
            if stamp < last_ms:
                raise ValueError("EV IMU timestamps move backward")
            if stamp == last_ms:
                repeated_ms += 1
                if axes == previous_axes:
                    exact_duplicate += 1
        if first_ms is None:
            first_ms = stamp
        last_ms = stamp
        previous_axes = axes
        count += 1
        for writer in writers.values():
            writer.add(stamp, axes)
    if count < 2 or last_ms == first_ms:
        raise ValueError("At least two EV IMU timestamps are required")
    outputs = {f"{rate}hz": writer.finish() for rate, writer in writers.items()}
    report = {
        "schema": "ev-imu-clock-binned-v1", "source": str(source),
        "source_imu_count": count, "first_device_timestamp_ms": first_ms,
        "last_device_timestamp_ms": last_ms, "source_span_s": (last_ms - first_ms) / 1000,
        "observed_mean_record_rate_hz": (count - 1) * 1000 / (last_ms - first_ms),
        "adjacent_equal_millisecond_timestamps": repeated_ms,
        "adjacent_equal_millisecond_timestamps_and_axes": exact_duplicate,
        "nominal_1920hz_index_vs_device_clock_end_difference_s":
            (count - 1) / 1920 - (last_ms - first_ms) / 1000,
        "method": "mean of source IMU values in each full device-clock 5 ms bin; stamp at bin end",
        "units": "gyro deg/s; acceleration m/s^2; original EV sensor axes",
        "limitations": "The input JSON does not establish the actual configured rate; no sub-ms acquisition timestamp or body-axis mapping is inferred",
        "outputs": outputs,
    }
    (output_dir / "ev_imu_decimation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_dir", type=Path, nargs="?",
                        help="Output folder; defaults to outputs/YYYY-MM-DD_HH-MM-SS_ev_200hz")
    args = parser.parse_args()
    output_dir = args.output_dir or Path("outputs") / (
        datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d_%H-%M-%S") + "_ev_200hz")
    print(f"Results folder: {output_dir}")
    print(json.dumps(decimate(args.input_json, output_dir), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
