#!/usr/bin/env python3
"""Small sbgECom parser for InEKF replay inputs.

The parser keeps decoded IMU and GNSS position samples in memory. It does not
write extracted sensor data to binary files; callers can feed the yielded
samples directly into an estimator or a replay harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import struct
from pathlib import Path
from typing import Iterable, Iterator


SYNC = b"\xff\x5a"
ETX = 0x33
CLASS_LOG_ECOM_0 = 0x00

MSG_IMU_DATA = 3
MSG_GPS1_POS = 14
MSG_GPS2_POS = 17
MSG_GPS1_RAW = 31
MSG_GPS2_RAW = 38
MSG_IMU_SHORT = 44

IMU_SHORT_ACCEL_SCALE = 1048576.0
IMU_SHORT_GYRO_SCALE_STD = 67108864.0
IMU_SHORT_GYRO_SCALE_HIGH = 12304174.0
IMU_GYROS_USE_HIGH_SCALE = 1 << 10


@dataclass(frozen=True)
class SbgFrame:
    msg: int
    msg_class: int
    payload: bytes
    offset: int


@dataclass(frozen=True)
class ImuSample:
    timestamp_us: int
    stamp: float
    status: int
    wx: float
    wy: float
    wz: float
    ax: float
    ay: float
    az: float
    source: str


@dataclass(frozen=True)
class GnssPositionSample:
    timestamp_us: int
    stamp: float
    status_type: int
    tow_ms: int
    latitude: float
    longitude: float
    altitude: float
    lat_acc: float
    lon_acc: float
    alt_acc: float
    num_sv_used: int
    base_station_id: int
    diff_age: int | float | None
    num_sv_tracked: int
    status_ext: int
    receiver: int

    @property
    def solution_status(self) -> int:
        return self.status_type & 0x3F

    @property
    def position_type(self) -> int:
        return (self.status_type >> 6) & 0x3F

    @property
    def is_solution_computed(self) -> bool:
        return self.solution_status == 0 and self.position_type != 0


class ReplayEventType(str, Enum):
    IMU = "imu"
    GNSS_POSITION = "gnss_position"


@dataclass(frozen=True)
class ReplayEvent:
    stamp: float
    event_type: ReplayEventType
    sample: ImuSample | GnssPositionSample


def calc_crc(data: bytes) -> int:
    crc = 0
    poly = 0x8408
    for value in data:
        crc ^= value
        for _ in range(8):
            carry = crc & 1
            crc >>= 1
            if carry:
                crc ^= poly
    return crc & 0xFFFF


def iter_standard_frames(blob: bytes) -> Iterator[SbgFrame]:
    pos = 0
    while True:
        start = blob.find(SYNC, pos)
        if start < 0:
            return
        if start + 8 > len(blob):
            return

        msg = blob[start + 2]
        msg_class = blob[start + 3]
        length = int.from_bytes(blob[start + 4 : start + 6], "little")
        data_start = start + 6
        data_end = data_start + length
        crc_end = data_end + 2
        etx_index = crc_end

        if etx_index >= len(blob):
            return

        if blob[etx_index] != ETX:
            pos = start + 1
            continue

        expected_crc = int.from_bytes(blob[data_end:crc_end], "little")
        crc_region = blob[start + 2 : data_end]
        if calc_crc(crc_region) != expected_crc:
            pos = start + 1
            continue

        yield SbgFrame(msg=msg, msg_class=msg_class & 0x7F, payload=blob[data_start:data_end], offset=start)
        pos = etx_index + 1


def read_frames(path: Path) -> Iterator[SbgFrame]:
    yield from iter_standard_frames(path.read_bytes())


def parse_imu_data(payload: bytes) -> ImuSample:
    if len(payload) < 58:
        raise ValueError(f"IMU_DATA payload is too short: {len(payload)} bytes")

    values = struct.unpack_from("<IH3f3ff3f3f", payload)
    timestamp_us = values[0]
    status = values[1]
    ax, ay, az = values[2:5]
    wx, wy, wz = values[5:8]
    return ImuSample(
        timestamp_us=timestamp_us,
        stamp=timestamp_us * 1e-6,
        status=status,
        wx=wx,
        wy=wy,
        wz=wz,
        ax=ax,
        ay=ay,
        az=az,
        source="IMU_DATA",
    )


def parse_imu_short(payload: bytes) -> ImuSample:
    if len(payload) < 32:
        raise ValueError(f"IMU_SHORT payload is too short: {len(payload)} bytes")

    timestamp_us, status, dvx, dvy, dvz, dax, day, daz, _temperature = struct.unpack_from(
        "<IH3i3ih", payload
    )
    gyro_scale = (
        IMU_SHORT_GYRO_SCALE_HIGH
        if status & IMU_GYROS_USE_HIGH_SCALE
        else IMU_SHORT_GYRO_SCALE_STD
    )
    return ImuSample(
        timestamp_us=timestamp_us,
        stamp=timestamp_us * 1e-6,
        status=status,
        wx=dax / gyro_scale,
        wy=day / gyro_scale,
        wz=daz / gyro_scale,
        ax=dvx / IMU_SHORT_ACCEL_SCALE,
        ay=dvy / IMU_SHORT_ACCEL_SCALE,
        az=dvz / IMU_SHORT_ACCEL_SCALE,
        source="IMU_SHORT",
    )


def parse_gps_pos(payload: bytes, receiver: int) -> GnssPositionSample:
    if len(payload) < 62:
        raise ValueError(f"GPS{receiver}_POS payload is too short: {len(payload)} bytes")

    unpacked = struct.unpack_from("<IIIdddffffBHHBI", payload)
    (
        timestamp_us,
        status_type,
        tow_ms,
        latitude,
        longitude,
        altitude,
        _undulation,
        lat_acc,
        lon_acc,
        alt_acc,
        num_sv_used,
        base_station_id,
        diff_age,
        num_sv_tracked,
        status_ext,
    ) = unpacked
    return GnssPositionSample(
        timestamp_us=timestamp_us,
        stamp=timestamp_us * 1e-6,
        status_type=status_type,
        tow_ms=tow_ms,
        latitude=latitude,
        longitude=longitude,
        altitude=altitude,
        lat_acc=lat_acc,
        lon_acc=lon_acc,
        alt_acc=alt_acc,
        num_sv_used=num_sv_used,
        base_station_id=base_station_id,
        diff_age=diff_age,
        num_sv_tracked=num_sv_tracked,
        status_ext=status_ext,
        receiver=receiver,
    )


def decode_frame(frame: SbgFrame) -> ImuSample | GnssPositionSample | None:
    if frame.msg_class != CLASS_LOG_ECOM_0:
        return None
    if frame.msg == MSG_IMU_SHORT:
        return parse_imu_short(frame.payload)
    if frame.msg == MSG_IMU_DATA:
        return parse_imu_data(frame.payload)
    if frame.msg == MSG_GPS1_POS:
        return parse_gps_pos(frame.payload, receiver=1)
    if frame.msg == MSG_GPS2_POS:
        return parse_gps_pos(frame.payload, receiver=2)
    return None


def load_replay_events(path: Path) -> list[ReplayEvent]:
    if path.suffix.lower() == ".json":
        return load_json_replay_events(path)

    events: list[ReplayEvent] = []
    for frame in read_frames(path):
        sample = decode_frame(frame)
        if isinstance(sample, ImuSample):
            events.append(ReplayEvent(sample.stamp, ReplayEventType.IMU, sample))
        elif isinstance(sample, GnssPositionSample):
            events.append(ReplayEvent(sample.stamp, ReplayEventType.GNSS_POSITION, sample))
    events.sort(key=lambda event: event.stamp)
    return events


def _raw_status(value) -> int:
    if isinstance(value, dict):
        raw = value.get("raw", 0)
    else:
        raw = value
    return int(raw or 0)


def _vec3(decoded: dict, key: str) -> tuple[float, float, float]:
    value = decoded[key]
    return float(value["x"]), float(value["y"]), float(value["z"])


def parse_json_imu_frame(frame: dict) -> ImuSample:
    decoded = frame["decoded"]
    ax, ay, az = _vec3(decoded, "accel_0_mps2")
    wx, wy, wz = _vec3(decoded, "gyro_0_rps")
    timestamp_us = int(decoded["time_stamp_us"])
    return ImuSample(
        timestamp_us=timestamp_us,
        stamp=timestamp_us * 1e-6,
        status=_raw_status(decoded.get("imu_status")),
        wx=wx,
        wy=wy,
        wz=wz,
        ax=ax,
        ay=ay,
        az=az,
        source="JSON_IMU_DATA",
    )


def parse_json_gps_pos_frame(frame: dict) -> GnssPositionSample:
    decoded = frame["decoded"]
    msg_name = frame.get("msg_name", "")
    receiver = 2 if "GPS2" in msg_name else 1
    timestamp_us = int(decoded["time_stamp_us"])
    position = decoded["position"]
    accuracy = decoded["accuracy_m"]
    return GnssPositionSample(
        timestamp_us=timestamp_us,
        stamp=timestamp_us * 1e-6,
        status_type=_raw_status(decoded.get("status_type")),
        tow_ms=int(decoded["gps_tow_ms"]),
        latitude=float(position["latitude_deg"]),
        longitude=float(position["longitude_deg"]),
        altitude=float(position["altitude_msl_m"]),
        lat_acc=float(accuracy["latitude"]),
        lon_acc=float(accuracy["longitude"]),
        alt_acc=float(accuracy["altitude"]),
        num_sv_used=int(decoded.get("num_sv_used") or 0),
        base_station_id=int(decoded["base_station_id"]) if decoded.get("base_station_id") is not None else 0,
        diff_age=decoded.get("diff_age_s"),
        num_sv_tracked=int(decoded.get("num_sv_tracked") or 0),
        status_ext=_raw_status(decoded.get("status_ext")),
        receiver=receiver,
    )


def load_json_replay_events(path: Path) -> list[ReplayEvent]:
    document = json.loads(path.read_text(encoding="utf-8"))
    events: list[ReplayEvent] = []
    for frame in document.get("frames", []):
        if not frame.get("crc_ok", True):
            continue
        msg_name = frame.get("msg_name")
        if msg_name == "SBG_ECOM_LOG_IMU_DATA":
            sample = parse_json_imu_frame(frame)
            events.append(ReplayEvent(sample.stamp, ReplayEventType.IMU, sample))
        elif msg_name in {"SBG_ECOM_LOG_GPS1_POS", "SBG_ECOM_LOG_GPS2_POS"}:
            sample = parse_json_gps_pos_frame(frame)
            events.append(ReplayEvent(sample.stamp, ReplayEventType.GNSS_POSITION, sample))
    events.sort(key=lambda event: event.stamp)
    return events


def split_samples(events: Iterable[ReplayEvent]) -> tuple[list[ImuSample], list[GnssPositionSample]]:
    imu: list[ImuSample] = []
    gnss: list[GnssPositionSample] = []
    for event in events:
        if event.event_type == ReplayEventType.IMU:
            imu.append(event.sample)  # type: ignore[arg-type]
        elif event.event_type == ReplayEventType.GNSS_POSITION:
            gnss.append(event.sample)  # type: ignore[arg-type]
    return imu, gnss
