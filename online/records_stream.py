#!/usr/bin/env python3
"""Stream SBG and EV2 records JSON into the online InEKF observation protocol."""

from __future__ import annotations

from collections import Counter
import heapq
import json
import math
import re
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ekf_inekf_sbg_pipeline"
sys.path.insert(0, str(BASE / "pipeline"))

from geodesy import ecef_to_enu, lla_to_ecef  # noqa: E402
from export_raw_imu_ahrs_csv import (  # noqa: E402
    delta_quaternion, load_vector, normalize, quaternion_multiply,
    quaternion_to_rpy, rpy_to_quaternion, wrap,
)
from prepare_current_inputs import FILTER_CUTOFF_HZ, SOS, lever_arm_enu  # noqa: E402

KINDS = {"imu": "I", "gps_position": "P", "gps_heading": "H"}
IMU_STATUS_MASK = 0x3FF
TIME_EPS_S = 1e-9

# Input rates are nominal. Each continuous segment is checked using timestamps.
IMU_INPUT_RATE_HZ = {"sbg": 200.0, "ev_series": 240.0}
IMU_OUTPUT_RATE_HZ = 100.0
IMU_EVENT_HOLD_S = 0.01  # Allow one input interval for EV interpolation.
EVENT_PRIORITY = {"P": 0, "H": 1, "V": 2, "X": 2, "Y": 2, "R": 3, "I": 4}

# Set the same WGS84 origin for both SBG and EV2 runs.
# Order: latitude [deg], longitude [deg], ellipsoidal height [m].
# Example: ENU_ORIGIN_LLA = (35.000000, 139.000000, 50.0)
ENU_ORIGIN_LLA = (35.634536, 139.833376, 50.0)


def common_origin_lla() -> tuple[float, float, float]:
    """Return the configured WGS84 origin as latitude, longitude and height."""
    if ENU_ORIGIN_LLA is None:
        raise ValueError("Set ENU_ORIGIN_LLA in records_stream.py")
    try:
        lat, lon, height = (float(value) for value in ENU_ORIGIN_LLA)
    except (TypeError, ValueError) as exc:
        raise ValueError("ENU_ORIGIN_LLA must contain latitude, longitude, height") from exc
    if not all(math.isfinite(x) for x in (lat, lon, height)) or not (
        -90 <= lat <= 90 and -180 <= lon <= 180
    ):
        raise ValueError("Invalid ENU_ORIGIN_LLA")
    return lat, lon, height


def local_enu_vector_to_ecef(vector, lat_deg: float, lon_deg: float) -> np.ndarray:
    """Rotate a vector from the local ENU frame into ECEF (no translation)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    slat, clat = math.sin(lat), math.cos(lat)
    slon, clon = math.sin(lon), math.cos(lon)
    east, north, up = vector
    return np.asarray([
        -slon * east - slat * clon * north + clat * clon * up,
        clon * east - slat * slon * north + clat * slon * up,
        clat * north + slat * up,
    ])


def iter_records(path: Path, chunk_size: int = 262144):
    """Read top-level records one object at a time, independent of JSON layout."""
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
                    raise ValueError(f"malformed record near JSON offset {exc.pos}") from exc
                buffer, position = buffer[position:] + part, 0
                continue
            if not isinstance(record, dict):
                raise ValueError("record must be a JSON object")
            yield record
            position = end
            if position >= chunk_size:
                buffer, position = buffer[position:], 0


def valid_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def quality(kind: str, v: dict, device_type: str) -> bool:
    if not valid_number(v.get("device_timestamp_us")) or v["device_timestamp_us"] <= 0:
        return False
    if device_type == "ev_series":
        # EV2 records are emitted after frame/CRC validation. SBG status bits
        # and decoded flags are not part of the EV2 JSON.
        if v.get("decoded") is False:
            return False
        if kind == "imu":
            return all(valid_number(v.get(k)) for k in ("gx", "gy", "gz", "ax", "ay", "az"))
        if kind == "gps_position":
            keys = ("latitude", "longitude", "altitude", "latitude_accuracy_m",
                    "longitude_accuracy_m", "altitude_accuracy_m")
            return (all(valid_number(v.get(k)) for k in keys)
                    and -90 <= v["latitude"] <= 90 and -180 <= v["longitude"] <= 180
                    and all(v[k] > 0 for k in keys[-3:]))
        if kind == "gps_heading":
            return (valid_number(v.get("true_heading_deg"))
                    and 0 <= v["true_heading_deg"] < 360
                    and valid_number(v.get("true_heading_accuracy_deg"))
                    and v["true_heading_accuracy_deg"] > 0)
        return False

    if v.get("decoded") is not True:
        return False
    if kind == "imu":
        return (valid_number(v.get("status")) and int(v["status"]) & IMU_STATUS_MASK == IMU_STATUS_MASK
                and all(valid_number(v.get(key)) for key in ("gx", "gy", "gz", "ax", "ay", "az")))
    if kind == "gps_position":
        keys = ("status", "latitude", "longitude", "altitude", "latitude_accuracy_m",
                "longitude_accuracy_m", "altitude_accuracy_m")
        if not all(valid_number(v.get(key)) for key in keys):
            return False
        status = int(v["status"])
        return (status & 0x3F == 0 and (status >> 6) & 0x3F != 0
                and -90 <= v["latitude"] <= 90 and -180 <= v["longitude"] <= 180
                and all(v[key] > 0 for key in keys[-3:]))
    if kind == "gps_heading":
        keys = ("status_code", "true_heading_deg", "true_heading_accuracy_deg", "pitch_deg")
        return (all(valid_number(v.get(key)) for key in keys)
                and int(v["status_code"]) == 0 and v.get("baseline_valid") is True
                and 0 <= v["true_heading_deg"] < 360 and v["true_heading_accuracy_deg"] > 0)
    return False


def detect_device_type(path: Path) -> str:
    # Older SBG files may omit device_type. EV2 writes it in the header.
    with path.open(encoding="utf-8") as stream:
        header = stream.read(65536)
    match = re.search(r'"device_type"\s*:\s*"([^"]+)"', header)
    device = match.group(1) if match else "sbg"
    if device not in ("sbg", "ev_series"):
        raise ValueError(f"Unsupported device_type: {device}")
    return device


def position_std_enu(device_type: str, v: dict) -> tuple[float, float, float]:
    values = (v["longitude_accuracy_m"], v["latitude_accuracy_m"], v["altitude_accuracy_m"])
    # Both devices provide position standard deviations in meters.
    return tuple(float(x) for x in values)


class CausalImu:
    """Raw-IMU AHRS and filtered 100 Hz events, one input sample at a time."""

    def __init__(self, device_type: str):
        self.input_rate_hz = IMU_INPUT_RATE_HZ[device_type]
        self.integer_decimation = self.input_rate_hz == 2 * IMU_OUTPUT_RATE_HZ
        self.sos = (SOS if device_type == "sbg" and self.input_rate_hz == 200.0 else
                    butter(2, FILTER_CUTOFF_HZ, btype="lowpass",
                           fs=self.input_rate_hz, output="sos"))
        config = BASE / "config/imu_measurement_sample_std.yaml"
        self.gyro_bias = load_vector(config, "priors", "gyroscope_bias")
        self.accel_bias = load_vector(config, "priors", "accelerometer_bias")
        self.quaternion = None
        self.previous_stamp = None
        self.zi = None
        self.segment_index = 0
        self.segment_start = None
        self.next_output_index = 0
        self.previous_filtered = None
        self.raw_seq = 0
        self.filtered_seq = 0

    def accept(self, stamp: float, v: dict) -> list[tuple[float, str]]:
        axes = np.asarray([v[key] for key in ("gx", "gy", "gz", "ax", "ay", "az")], dtype=float)
        interval = None if self.previous_stamp is None else stamp - self.previous_stamp
        if interval is not None and interval <= 0:
            raise ValueError("IMU timestamps must increase")
        angular = axes[:3] * np.asarray([1., -1., -1.]) - self.gyro_bias
        acceleration = axes[3:] * np.asarray([1., -1., -1.]) - self.accel_bias
        valid_acceleration = np.linalg.norm(acceleration) > 1e-6
        accel_roll = math.atan2(acceleration[1], acceleration[2]) if valid_acceleration else 0.
        accel_pitch = (math.atan2(-acceleration[0], math.hypot(acceleration[1], acceleration[2]))
                       if valid_acceleration else 0.)
        if self.quaternion is None:
            self.quaternion = rpy_to_quaternion(accel_roll, accel_pitch, 0.)
        else:
            dt = max(0., min(interval, .1))
            self.quaternion = normalize(quaternion_multiply(
                self.quaternion, delta_quaternion(*angular, dt)))
            roll, pitch, yaw = quaternion_to_rpy(self.quaternion)
            if valid_acceleration:
                gain = dt / (2.0 + dt)
                roll = wrap(roll + gain * wrap(accel_roll - roll))
                pitch = wrap(pitch + gain * wrap(accel_pitch - pitch))
                self.quaternion = normalize(rpy_to_quaternion(roll, pitch, yaw))
        roll, pitch, _ = quaternion_to_rpy(self.quaternion)
        result = [(stamp, f"R,{self.raw_seq},{stamp:.9f},{roll},{pitch},{math.radians(.5)}\n")]
        self.raw_seq += 1
        nominal_dt = 1.0 / self.input_rate_hz
        if interval is None or not .7 * nominal_dt <= interval <= 1.3 * nominal_dt:
            self.zi = sosfilt_zi(self.sos)[:, :, None] * axes[None, None, :]
            self.segment_index = 0
            self.segment_start = stamp
            self.next_output_index = 0
            self.previous_filtered = None
        filtered, self.zi = sosfilt(self.sos, axes[None, :], axis=0, zi=self.zi)

        def emit(t, values):
            fields = ["I", str(self.filtered_seq), f"{t:.9f}",
                      *(f"{item:.17g}" for item in values)]
            result.append((t, ",".join(fields) + "\n"))
            self.filtered_seq += 1

        if self.integer_decimation:
            # Preserve the SBG 200 Hz -> 100 Hz sample selection.
            if self.segment_index % 2 == 0:
                emit(stamp, filtered[0])
        elif self.previous_filtered is None:
            emit(stamp, filtered[0])
            self.next_output_index = 1
        else:
            # Interpolate filtered samples onto a 10 ms grid. The right sample
            # arrives before the event is released, so the event has up to one
            # input interval of availability delay.
            target = self.segment_start + self.next_output_index / IMU_OUTPUT_RATE_HZ
            while target <= stamp + TIME_EPS_S:
                alpha = (target - self.previous_stamp) / interval
                alpha = min(1.0, max(0.0, alpha))
                emit(target, self.previous_filtered + alpha * (filtered[0] - self.previous_filtered))
                self.next_output_index += 1
                target = self.segment_start + self.next_output_index / IMU_OUTPUT_RATE_HZ
        self.previous_filtered = filtered[0].copy()
        self.segment_index += 1
        self.previous_stamp = stamp
        return result


class RecordsStream:
    """Bounded sensor-time reorder and independent I01 quality checks."""

    def __init__(self, source: Path, reorder_window_s: float = .5):
        self.source = source
        self.device_type = detect_device_type(source)
        self.reorder_window_s = reorder_window_s
        self.imu = CausalImu(self.device_type)
        self.last_hdt = None
        self.origin_lla = common_origin_lla()
        self.origin_ecef = lla_to_ecef(*self.origin_lla)
        self.seq = Counter()
        self.counts = Counter()

    @staticmethod
    def _line(kind: str, seq: int, stamp: float, *values) -> str:
        return ",".join([kind, str(seq), f"{stamp:.9f}", *(str(v) for v in values)]) + "\n"

    def _group(self, stamp: float, group: list[tuple[str, dict]]):
        accepted = {}
        rejected = set()
        for kind in KINDS:
            same = [v for channel, v in group if channel == kind]
            if same and all(quality(kind, v, self.device_type) for v in same) and len(same) == 1:
                accepted[kind] = same[0]
            elif same:
                self.counts[f"{kind}_rejected"] += len(same)
                rejected.add(kind)
        result = []
        hdt = accepted.get("gps_heading")
        if hdt:
            self.last_hdt = {"stamp": stamp, "true_heading_deg": hdt["true_heading_deg"],
                             "pitch_deg": (hdt["pitch_deg"] if valid_number(hdt.get("pitch_deg")) else 0.0)}
        position = accepted.get("gps_position")
        if position:
            lla = (position["latitude"], position["longitude"], position["altitude"])
            ecef = lla_to_ecef(*lla)
            if self.last_hdt is not None:
                enu = ecef_to_enu(ecef - self.origin_ecef, self.origin_lla[0], self.origin_lla[1])
                # The helper returns the lever in the ENU frame at the fix.
                # Rotate that vector into the shared origin's ENU frame.
                lever_ecef = local_enu_vector_to_ecef(lever_arm_enu(self.last_hdt), lla[0], lla[1])
                lever = ecef_to_enu(lever_ecef, self.origin_lla[0], self.origin_lla[1])
                # The origin is fixed in WGS84; do not shift it by the first lever.
                xyz = enu - lever
                result.append(self._line("P", self.seq["P"], stamp,
                                         *(f"{x:.17g}" for x in xyz),
                                         *position_std_enu(self.device_type, position)))
                self.seq["P"] += 1
            else:
                self.counts["position_before_hdt_skipped"] += 1
                result.append(self._line("V", self.seq["V"], stamp))
                self.seq["V"] += 1
        if hdt:
            result.append(self._line("H", self.seq["H"], stamp,
                                     hdt["true_heading_deg"], hdt["true_heading_accuracy_deg"]))
            self.seq["H"] += 1
        for kind, event in (("gps_position", "X"), ("gps_heading", "Y")):
            if kind in rejected:
                result.append(self._line(event, self.seq[event], stamp))
                self.seq[event] += 1
        timed_result = [(stamp, line) for line in result]
        if "imu" in accepted:
            timed_result.extend(self.imu.accept(stamp, accepted["imu"]))
        for event_stamp, line in timed_result:
            self.counts[line[0]] += 1
            yield event_stamp, line

    def events(self):
        pending = []
        ready = []
        max_stamp = -math.inf
        last_emitted = -math.inf
        sequence = 0
        output_sequence = 0

        def drain(watermark):
            nonlocal last_emitted, output_sequence
            while pending and pending[0][0] < watermark - TIME_EPS_S:
                stamp = pending[0][0]
                group = []
                while pending and abs(pending[0][0] - stamp) <= TIME_EPS_S:
                    _, _, kind, values = heapq.heappop(pending)
                    group.append((kind, values))
                if stamp < last_emitted - TIME_EPS_S:
                    raise ValueError("Records exceed the configured reorder window")
                last_emitted = stamp
                # EV interpolation may produce an I event slightly earlier
                # than the raw sample that completed it. Merge all event types
                # by measurement time before sending them to the EKF.
                for event_stamp, line in self._group(stamp, group):
                    heapq.heappush(ready, (event_stamp, EVENT_PRIORITY[line[0]], output_sequence, line))
                    output_sequence += 1
                while ready and ready[0][0] < stamp - IMU_EVENT_HOLD_S - TIME_EPS_S:
                    event_stamp, _, _, line = heapq.heappop(ready)
                    yield event_stamp, line

        for record in iter_records(self.source):
            kind = record.get("kind")
            if kind not in KINDS:
                continue
            values = record.get("values")
            if not isinstance(values, dict) or not valid_number(values.get("device_timestamp_us")):
                self.counts[f"{kind}_invalid_timestamp"] += 1
                continue
            if values.get("device_timestamp_basis") == "device_uptime_us":
                raise ValueError("device_timestamp_us is device uptime; UTC Unix time is required")
            stamp = values["device_timestamp_us"] * 1e-6
            if stamp < last_emitted - TIME_EPS_S:
                raise ValueError(f"Record at {stamp} s exceeds {self.reorder_window_s} s reorder window")
            heapq.heappush(pending, (stamp, sequence, kind, values))
            sequence += 1
            max_stamp = max(max_stamp, stamp)
            yield from drain(max_stamp - self.reorder_window_s)
        yield from drain(math.inf)
        while ready:
            event_stamp, _, _, line = heapq.heappop(ready)
            yield event_stamp, line

