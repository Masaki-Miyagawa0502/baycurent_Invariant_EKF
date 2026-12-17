#!/usr/bin/env python3
"""I01 sensor input contract and bounded-memory SBG JSON audit."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Iterator, Mapping


class Quality(str, Enum):
    VALID = "valid"
    MISSING = "missing"
    INVALID = "invalid"


@dataclass(frozen=True)
class Assessment:
    channel: str
    quality: Quality
    reason: str
    stamp_s: float | None


FRAME_CHANNEL = {
    "SBG_ECOM_LOG_IMU_DATA": "imu",
    "SBG_ECOM_LOG_GPS1_POS": "gnss_position",
    "SBG_ECOM_LOG_GPS1_HDT": "hdt",
}
CHANNELS = ("imu", "gnss_position", "hdt", "ahrs")
IMU_REQUIRED_STATUS_BITS = 0x03FF  # COM, BIT, six axes, accel/gyro in range


def _field(parent: Mapping, *path: str):
    value = parent
    for key in path:
        if not isinstance(value, Mapping) or key not in value or value[key] is None:
            raise KeyError(".".join(path))
        value = value[key]
    return value


def _number(parent: Mapping, *path: str) -> float:
    value = _field(parent, *path)
    if isinstance(value, bool):
        raise ValueError(".".join(path))
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(".".join(path))
    return result


def _integer(parent: Mapping, *path: str) -> int:
    value = _field(parent, *path)
    if isinstance(value, bool):
        raise ValueError(".".join(path))
    result = int(value)
    if result != value:
        raise ValueError(".".join(path))
    return result


def _stamp(decoded: Mapping) -> float:
    timestamp_us = _integer(decoded, "time_stamp_us")
    if timestamp_us < 0:
        raise ValueError("time_stamp_us")
    return timestamp_us * 1e-6


def classify_frame(frame: Mapping) -> Assessment | None:
    """Classify one SBG frame; unrelated messages are ignored."""
    channel = FRAME_CHANNEL.get(frame.get("msg_name"))
    if channel is None:
        return None
    stamp = None
    try:
        if _field(frame, "crc_ok") is not True:
            return Assessment(channel, Quality.INVALID, "crc_failed", None)
        decoded = _field(frame, "decoded")
        stamp = _stamp(decoded)
        if channel == "imu":
            if _integer(decoded, "imu_status", "raw") & IMU_REQUIRED_STATUS_BITS != IMU_REQUIRED_STATUS_BITS:
                return Assessment(channel, Quality.INVALID, "imu_status", stamp)
            for key in ("accel_0_mps2", "gyro_0_rps"):
                for axis in ("x", "y", "z"):
                    _number(decoded, key, axis)
        elif channel == "gnss_position":
            status = _integer(decoded, "status_type", "raw")
            if (status & 0x3F) != 0 or ((status >> 6) & 0x3F) == 0:
                return Assessment(channel, Quality.INVALID, "position_status", stamp)
            lat = _number(decoded, "position", "latitude_deg")
            lon = _number(decoded, "position", "longitude_deg")
            _number(decoded, "position", "altitude_msl_m")
            if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                return Assessment(channel, Quality.INVALID, "coordinate_range", stamp)
            for axis in ("latitude", "longitude", "altitude"):
                if _number(decoded, "accuracy_m", axis) <= 0:
                    return Assessment(channel, Quality.INVALID, "accuracy_m", stamp)
        else:
            if _integer(decoded, "status", "status_code") != 0:
                return Assessment(channel, Quality.INVALID, "hdt_status", stamp)
            if _field(decoded, "status", "baseline_valid") is not True:
                return Assessment(channel, Quality.INVALID, "baseline_invalid", stamp)
            heading = _number(decoded, "true_heading_deg")
            if not 0 <= heading < 360:
                return Assessment(channel, Quality.INVALID, "heading_range", stamp)
            if _number(decoded, "true_heading_accuracy_deg") <= 0:
                return Assessment(channel, Quality.INVALID, "heading_accuracy", stamp)
            if "pitch_deg" in decoded:
                _number(decoded, "pitch_deg")
    except KeyError as exc:
        return Assessment(channel, Quality.MISSING, f"missing_field:{exc.args[0]}", stamp)
    except (TypeError, ValueError, OverflowError) as exc:
        return Assessment(channel, Quality.INVALID, f"bad_value:{exc}", stamp)
    return Assessment(channel, Quality.VALID, "ok", stamp)


def classify_ahrs_row(row: Mapping) -> Assessment:
    stamp = None
    try:
        stamp = _number(row, "stamp")
        if stamp < 0:
            raise ValueError("stamp")
        roll = _number(row, "roll_rad")
        pitch = _number(row, "pitch_rad")
        std = _number(row, "std_rad")
        if not -math.pi <= roll <= math.pi:
            return Assessment("ahrs", Quality.INVALID, "roll_range", stamp)
        if not -math.pi / 2 <= pitch <= math.pi / 2:
            return Assessment("ahrs", Quality.INVALID, "pitch_range", stamp)
        if std <= 0:
            return Assessment("ahrs", Quality.INVALID, "std_rad", stamp)
    except KeyError as exc:
        return Assessment("ahrs", Quality.MISSING, f"missing_field:{exc.args[0]}", stamp)
    except (TypeError, ValueError, OverflowError) as exc:
        return Assessment("ahrs", Quality.INVALID, f"bad_value:{exc}", stamp)
    return Assessment("ahrs", Quality.VALID, "ok", stamp)


def iter_sbg_json_frames(path: Path, chunk_size: int = 262144) -> Iterator[dict]:
    """Iterate top-level frames without loading the full log in RAM."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as stream:
        buffer = ""
        while '"frames"' not in buffer:
            part = stream.read(chunk_size)
            if not part or len(buffer) > 8 * 1024 * 1024:
                raise ValueError("top-level frames array not found")
            buffer += part
        start = buffer.index('"frames"') + len('"frames"')
        while "[" not in buffer[start:]:
            part = stream.read(chunk_size)
            if not part:
                raise ValueError("top-level frames array not found")
            buffer += part
        position = buffer.index("[", start) + 1
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position == len(buffer):
                part = stream.read(chunk_size)
                if not part:
                    raise ValueError("truncated frames array")
                buffer = part
                position = 0
                continue
            if buffer[position] == "]":
                return
            try:
                frame, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as exc:
                part = stream.read(chunk_size)
                if not part or len(buffer) - position > 8 * 1024 * 1024:
                    raise ValueError(f"malformed frame near JSON offset {exc.pos}") from exc
                buffer = buffer[position:] + part
                position = 0
                continue
            if not isinstance(frame, dict):
                raise ValueError("frame must be a JSON object")
            yield frame
            position = end
            if position >= chunk_size:
                buffer = buffer[position:]
                position = 0


def audit(log_path: Path, ahrs_csv: Path | None = None) -> dict:
    counts: Counter = Counter()
    reasons: Counter = Counter()
    limits: dict[str, list[float | None]] = {name: [None, None] for name in CHANNELS}

    def add(item: Assessment) -> None:
        counts[(item.channel, item.quality.value)] += 1
        reasons[(item.channel, item.reason)] += 1
        if item.stamp_s is not None:
            bounds = limits[item.channel]
            bounds[0] = item.stamp_s if bounds[0] is None else min(bounds[0], item.stamp_s)
            bounds[1] = item.stamp_s if bounds[1] is None else max(bounds[1], item.stamp_s)

    for frame in iter_sbg_json_frames(log_path):
        result = classify_frame(frame)
        if result is not None:
            add(result)
    if ahrs_csv is not None and ahrs_csv.exists():
        with ahrs_csv.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                add(classify_ahrs_row(row))
    for channel in CHANNELS:
        if not any(counts[(channel, state.value)] for state in Quality):
            add(Assessment(channel, Quality.MISSING, "channel_absent", None))
    return {
        "schema": "i01-input-audit-v1",
        "source": str(log_path),
        "ahrs_source": str(ahrs_csv) if ahrs_csv else None,
        "channels": {
            channel: {
                "valid": counts[(channel, "valid")],
                "missing": counts[(channel, "missing")],
                "invalid": counts[(channel, "invalid")],
                "first_stamp_s": limits[channel][0],
                "last_stamp_s": limits[channel][1],
                "reasons": {
                    reason: count
                    for (name, reason), count in reasons.items()
                    if name == channel
                },
            }
            for channel in CHANNELS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit I01 SBG input quality.")
    parser.add_argument("log", type=Path, help="Parsed SBG JSON with a top-level frames array")
    parser.add_argument("--ahrs-csv", type=Path, help="IMU-derived common_ahrs_roll_pitch.csv")
    parser.add_argument("--output", type=Path, help="Write summary JSON to this path")
    args = parser.parse_args()
    result = audit(args.log, args.ahrs_csv)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
