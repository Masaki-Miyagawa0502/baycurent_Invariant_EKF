# #!/usr/bin/env python3
"""Stream SBG / EV Series records JSON into the online InEKF event protocol."""

from __future__ import annotations

from collections import Counter
import heapq
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.signal import sosfilt, sosfilt_zi

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ekf_inekf_sbg_pipeline"
sys.path.insert(0, str(BASE / "pipeline"))

from geodesy import ecef_to_enu, lla_to_ecef  # noqa: E402
from export_raw_imu_ahrs_csv import (  # noqa: E402
    delta_quaternion,
    load_vector,
    normalize,
    quaternion_multiply,
    quaternion_to_rpy,
    rpy_to_quaternion,
    wrap,
)
from prepare_current_inputs import SOS, lever_arm_enu  # noqa: E402

KINDS = {"imu": "I", "gps_position": "P", "gps_heading": "H"}
TIME_EPS_S = 1e-9
EV_HEADING_STD_DEG = 0.2


def iter_records(path: Path, chunk_size: int = 262144):
    """Read top-level records one object at a time."""
    decoder = json.JSONDecoder()

    with path.open(encoding="utf-8") as stream:
        buffer = ""

        while '"records"' not in buffer:
            part = stream.read(chunk_size)
            if not part or len(buffer) > 8 * 1024 * 1024:
                raise ValueError("top-level records array not found")
            buffer += part

        start = buffer.index('"records"') + len('"records"')
        while "[" not in buffer[start:]:
            part = stream.read(chunk_size)
            if not part:
                raise ValueError("top-level records array not found")
            buffer += part

        position = buffer.index("[", start) + 1

        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1

            if position == len(buffer):
                part = stream.read(chunk_size)
                if not part:
                    raise ValueError("truncated records array")
                buffer, position = part, 0
                continue

            if buffer[position] == "]":
                return

            try:
                record, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as exc:
                part = stream.read(chunk_size)
                if not part or len(buffer) - position > 8 * 1024 * 1024:
                    raise ValueError(
                        f"malformed record near JSON offset {exc.pos}"
                    ) from exc
                buffer, position = buffer[position:] + part, 0
                continue

            if not isinstance(record, dict):
                raise ValueError("record must be a JSON object")

            yield record
            position = end

            if position >= chunk_size:
                buffer, position = buffer[position:], 0


def detect_device_type(path: Path) -> str:
    """Read the top-level device_type without loading the records array."""
    with path.open(encoding="utf-8") as stream:
        header = stream.read(65536)

    match = re.search(r'"device_type"\s*:\s*"([^"]+)"', header)
    if not match:
        raise ValueError("JSON needs a top-level device_type")

    device_type = match.group(1)
    if device_type not in ("sbg", "ev_series"):
        raise ValueError(f"Unsupported device_type: {device_type}")

    return device_type


def valid_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def record_stamp_s(values: dict) -> float:
    """Use the JSON's UTC Unix timestamp in microseconds."""
    if values.get("device_timestamp_basis") == "device_uptime_us":
        raise ValueError(
            "device_timestamp_us is device uptime, but UTC is required"
        )

    timestamp_us = values.get("device_timestamp_us")
    if not valid_number(timestamp_us) or timestamp_us <= 0:
        raise ValueError(
            "device_timestamp_us must be a positive UTC Unix timestamp in us"
        )

    return float(timestamp_us) * 1e-6


def heading_values(device_type: str, values: dict):
    """Return heading and its standard deviation in degrees."""
    if device_type == "ev_series":
        # Prefer the explicit COURSE field when available.
        heading = values.get(
            "course_deg",
            values.get("course", values.get("true_heading_deg")),
        )
        accuracy = values.get(
            "heading_std_deg",
            values.get("true_heading_accuracy_deg", EV_HEADING_STD_DEG),
        )
    else:
        heading = values.get("true_heading_deg")
        accuracy = values.get("true_heading_accuracy_deg")

    if not valid_number(heading) or not 0 <= heading < 360:
        raise ValueError("heading/course must be finite and in [0, 360)")
    if not valid_number(accuracy) or accuracy <= 0:
        raise ValueError("heading standard deviation must be positive")

    return float(heading), float(accuracy)


def quality(kind: str, values: dict, device_type: str) -> bool:
    """Check fields needed to construct EKF events, not GNSS status quality."""
    # EV's converter omits decoded=true for normal records and marks malformed
    # records decoded=false. SBG records may explicitly contain decoded=true.
    if values.get("decoded") is False:
        return False

    if kind == "imu":
        # The protocol's validity decision is CRC/frame handling upstream plus
        # finite six-axis values here. Status bits are intentionally not gated.
        return all(
            valid_number(values.get(key))
            for key in ("gx", "gy", "gz", "ax", "ay", "az")
        )

    if kind == "gps_position":
        if not all(
            valid_number(values.get(key))
            for key in ("latitude", "longitude", "altitude")
        ):
            return False

        if not (
            -90 <= values["latitude"] <= 90
            and -180 <= values["longitude"] <= 180
        ):
            return False

        if device_type == "ev_series":
            # HVAR/VVAR are variances in m²; zero variance is not usable by EKF.
            return (
                valid_number(values.get("hvar_m2"))
                and values["hvar_m2"] > 0
                and valid_number(values.get("vvar_m2"))
                and values["vvar_m2"] > 0
            )

        # SBG values are per-axis standard deviations in meters.
        return all(
            valid_number(values.get(key)) and values[key] > 0
            for key in (
                "latitude_accuracy_m",
                "longitude_accuracy_m",
                "altitude_accuracy_m",
            )
        )

    if kind == "gps_heading":
        try:
            heading_values(device_type, values)
        except ValueError:
            return False

        if device_type == "sbg":
            pitch = values.get("pitch_deg")
            return pitch is None or valid_number(pitch)

        return True

    return False


def position_std_enu(device_type: str, values: dict):
    """Return ENU standard deviations in meters."""
    if device_type == "ev_series":
        horizontal_std = math.sqrt(float(values["hvar_m2"]))
        vertical_std = math.sqrt(float(values["vvar_m2"]))
        return horizontal_std, horizontal_std, vertical_std

    # CSV/EKF order is East, North, Up.
    return (
        float(values["longitude_accuracy_m"]),
        float(values["latitude_accuracy_m"]),
        float(values["altitude_accuracy_m"]),
    )


class CausalImu:
    """FRD-to-FLU conversion, roll/pitch estimate, LPF and 2:1 decimation."""

    def __init__(self):
        config = BASE / "config/imu_measurement_sample_std.yaml"
        self.gyro_bias = load_vector(config, "priors", "gyroscope_bias")
        self.accel_bias = load_vector(config, "priors", "accelerometer_bias")
        self.quaternion = None
        self.previous_stamp = None
        self.zi = None
        self.segment_index = 0
        self.raw_seq = 0
        self.filtered_seq = 0

    def accept(self, stamp: float, values: dict) -> list[str]:
        # JSON inputs are rad/s and m/s² in SBG FRD coordinates.
        # EV is converted to the same FRD coordinates during JSON generation.
        axes = np.asarray(
            [
                values[key]
                for key in ("gx", "gy", "gz", "ax", "ay", "az")
            ],
            dtype=float,
        )
        if not np.isfinite(axes).all():
            raise ValueError("IMU values must be finite")

        interval = (
            None
            if self.previous_stamp is None
            else stamp - self.previous_stamp
        )
        if interval is not None and interval <= 0:
            raise ValueError("IMU timestamps must increase")

        # FRD -> FLU. Keep this for both SBG and EV Series inputs.
        angular = axes[:3] * np.asarray([1.0, -1.0, -1.0]) - self.gyro_bias
        acceleration = (
            axes[3:] * np.asarray([1.0, -1.0, -1.0]) - self.accel_bias
        )

        valid_acceleration = np.linalg.norm(acceleration) > 1e-6
        accel_roll = (
            math.atan2(acceleration[1], acceleration[2])
            if valid_acceleration
            else 0.0
        )
        accel_pitch = (
            math.atan2(
                -acceleration[0],
                math.hypot(acceleration[1], acceleration[2]),
            )
            if valid_acceleration
            else 0.0
        )

        if self.quaternion is None:
            self.quaternion = rpy_to_quaternion(accel_roll, accel_pitch, 0.0)
        else:
            dt = max(0.0, min(interval, 0.1))
            self.quaternion = normalize(
                quaternion_multiply(
                    self.quaternion,
                    delta_quaternion(*angular, dt),
                )
            )
            roll, pitch, yaw = quaternion_to_rpy(self.quaternion)
            if valid_acceleration:
                gain = dt / (2.0 + dt)
                roll = wrap(roll + gain * wrap(accel_roll - roll))
                pitch = wrap(pitch + gain * wrap(accel_pitch - pitch))
                self.quaternion = normalize(
                    rpy_to_quaternion(roll, pitch, yaw)
                )

        roll, pitch, _ = quaternion_to_rpy(self.quaternion)
        result = [
            f"R,{self.raw_seq},{stamp:.9f},"
            f"{roll},{pitch},{math.radians(0.5)}\n"
        ]
        self.raw_seq += 1

        if interval is None or not 0.0035 <= interval <= 0.0065:
            self.zi = sosfilt_zi(SOS)[:, :, None] * axes[None, None, :]
            self.segment_index = 0

        filtered, self.zi = sosfilt(
            SOS, axes[None, :], axis=0, zi=self.zi
        )

        if self.segment_index % 2 == 0:
            fields = [
                "I",
                str(self.filtered_seq),
                f"{stamp:.9f}",
                *(f"{item:.17g}" for item in filtered[0]),
            ]
            result.append(",".join(fields) + "\n")
            self.filtered_seq += 1

        self.segment_index += 1
        self.previous_stamp = stamp
        return result


class RecordsStream:
    """Reorder records and produce the I/P/H/R event protocol."""

    def __init__(self, source: Path, reorder_window_s: float = 0.5):
        self.source = source
        self.device_type = detect_device_type(source)
        self.reorder_window_s = reorder_window_s

        self.imu = CausalImu()
        self.last_hdt = None
        self.origin_lever = None
        self.origin_lla = None
        self.origin_ecef = None
        self.seq = Counter()
        self.counts = Counter()

    @staticmethod
    def _line(kind: str, seq: int, stamp: float, *values) -> str:
        return ",".join(
            [kind, str(seq), f"{stamp:.9f}", *(str(value) for value in values)]
        ) + "\n"

    def _group(self, stamp: float, group: list[tuple[str, dict]]):
        accepted = {}
        rejected = set()

        for kind in KINDS:
            same = [values for channel, values in group if channel == kind]
            if (
                len(same) == 1
                and quality(kind, same[0], self.device_type)
            ):
                accepted[kind] = same[0]
            elif same:
                self.counts[f"{kind}_rejected"] += len(same)
                rejected.add(kind)

        result = []

        hdt = accepted.get("gps_heading")
        if hdt:
            heading, accuracy = heading_values(self.device_type, hdt)
            pitch = hdt.get("pitch_deg", 0.0)
            self.last_hdt = {
                "stamp": stamp,
                "true_heading_deg": heading,
                "pitch_deg": pitch if valid_number(pitch) else 0.0,
            }

            if self.device_type == "sbg" and self.origin_lever is None:
                self.origin_lever = lever_arm_enu(self.last_hdt)

        position = accepted.get("gps_position")
        if position:
            lla = (
                float(position["latitude"]),
                float(position["longitude"]),
                float(position["altitude"]),
            )
            ecef = lla_to_ecef(*lla)

            if self.origin_lla is None:
                self.origin_lla, self.origin_ecef = lla, ecef

            enu = ecef_to_enu(
                ecef - self.origin_ecef,
                self.origin_lla[0],
                self.origin_lla[1],
            )

            if self.device_type == "ev_series":
                # EV JSON already contains the SBG IMU reference-point position.
                xyz = enu
            elif self.last_hdt is not None:
                # Preserve the established SBG antenna-to-IMU correction.
                lever = lever_arm_enu(self.last_hdt)
                xyz = (
                    enu
                    - np.asarray(lever)
                    + np.asarray(self.origin_lever)
                )
            else:
                self.counts["position_before_hdt_skipped"] += 1
                result.append(self._line("V", self.seq["V"], stamp))
                self.seq["V"] += 1
                xyz = None

            if xyz is not None:
                std_enu = position_std_enu(self.device_type, position)
                result.append(
                    self._line(
                        "P",
                        self.seq["P"],
                        stamp,
                        *(f"{value:.17g}" for value in xyz),
                        *(f"{value:.17g}" for value in std_enu),
                    )
                )
                self.seq["P"] += 1

        if hdt:
            heading, accuracy = heading_values(self.device_type, hdt)
            result.append(
                self._line(
                    "H",
                    self.seq["H"],
                    stamp,
                    heading,
                    accuracy,
                )
            )
            self.seq["H"] += 1

        for kind, event in (
            ("gps_position", "X"),
            ("gps_heading", "Y"),
        ):
            if kind in rejected:
                result.append(self._line(event, self.seq[event], stamp))
                self.seq[event] += 1

        if "imu" in accepted:
            result.extend(self.imu.accept(stamp, accepted["imu"]))

        for line in result:
            self.counts[line[0]] += 1
            yield stamp, line

    def events(self):
        pending = []
        max_stamp = -math.inf
        last_emitted = -math.inf
        sequence = 0

        def drain(watermark):
            nonlocal last_emitted

            while pending and pending[0][0] < watermark - TIME_EPS_S:
                stamp = pending[0][0]
                group = []

                while pending and abs(pending[0][0] - stamp) <= TIME_EPS_S:
                    _, _, kind, values = heapq.heappop(pending)
                    group.append((kind, values))

                if stamp < last_emitted - TIME_EPS_S:
                    raise ValueError(
                        "Records exceed the configured reorder window"
                    )

                last_emitted = stamp
                yield from self._group(stamp, group)

        for record in iter_records(self.source):
            kind = record.get("kind")
            if kind not in KINDS:
                continue

            values = record.get("values")
            if not isinstance(values, dict):
                self.counts[f"{kind}_invalid_record"] += 1
                continue

            try:
                stamp = record_stamp_s(values)
            except ValueError:
                self.counts[f"{kind}_invalid_timestamp"] += 1
                raise

            if stamp < last_emitted - TIME_EPS_S:
                raise ValueError(
                    f"Record at {stamp} s exceeds the "
                    f"{self.reorder_window_s} s reorder window"
                )

            heapq.heappush(pending, (stamp, sequence, kind, values))
            sequence += 1
            max_stamp = max(max_stamp, stamp)
            yield from drain(max_stamp - self.reorder_window_s)

        yield from drain(math.inf)