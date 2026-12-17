#!/usr/bin/env python3
"""Translate HND_Converter SBG records v2 to the InEKF frames interface.

The HND JSON remains the canonical decoded output. This file only changes its
shape for the existing online/offline estimator; it does not decode binary data.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re


def records(path: Path):
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buffer = ""
        while '"records"' not in buffer:
            part = stream.read(262144)
            if not part or len(buffer) > 8_000_000:
                raise ValueError("HND records array not found")
            buffer += part
        start = buffer.index('"records"') + len('"records"')
        while "[" not in buffer[start:]:
            part = stream.read(262144)
            if not part:
                raise ValueError("HND records array not found")
            buffer += part
        position = buffer.index("[", start) + 1
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position == len(buffer):
                part = stream.read(262144)
                if not part:
                    raise ValueError("truncated HND records array")
                buffer, position = part, 0
                continue
            if buffer[position] == "]":
                return
            try:
                item, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as exc:
                part = stream.read(262144)
                if not part or len(buffer) - position > 8_000_000:
                    raise ValueError(f"malformed HND record near {exc.pos}") from exc
                buffer, position = buffer[position:] + part, 0
                continue
            if not isinstance(item, dict):
                raise ValueError("HND record must be an object")
            yield item
            position = end
            if position >= 262144:
                buffer, position = buffer[position:], 0


def finite(values: dict, *keys: str) -> bool:
    return all(isinstance(values.get(key), (int, float))
               and not isinstance(values[key], bool)
               and math.isfinite(values[key]) for key in keys)


def to_frame(record: dict) -> dict | None:
    values = record.get("values", {})
    if not isinstance(values, dict) or values.get("decoded") is not True:
        return None
    kind = record.get("kind")
    if not finite(values, "device_timestamp_us"):
        return None
    stamp = int(values["device_timestamp_us"])
    if stamp < 0 or stamp != values["device_timestamp_us"]:
        return None
    base = {"time_stamp_us": stamp}
    if kind == "imu" and finite(values, "status", "gx", "gy", "gz", "ax", "ay", "az"):
        name = "SBG_ECOM_LOG_IMU_DATA"
        decoded = {**base, "imu_status": {"raw": int(values["status"])},
                   "gyro_0_rps": dict(zip(("x", "y", "z"), (values["gx"], values["gy"], values["gz"]))),
                   "accel_0_mps2": dict(zip(("x", "y", "z"), (values["ax"], values["ay"], values["az"]))) }
    elif kind == "gps_position" and finite(values, "status", "latitude", "longitude", "altitude",
                                               "latitude_accuracy_m", "longitude_accuracy_m", "altitude_accuracy_m"):
        name = "SBG_ECOM_LOG_GPS1_POS"
        decoded = {**base, "status_type": {"raw": int(values["status"])},
                   "gps_tow_ms": int(values["gps_time_of_week_us"] / 1000)
                   if finite(values, "gps_time_of_week_us") else 0,
                   "position": {"latitude_deg": values["latitude"], "longitude_deg": values["longitude"],
                                "altitude_msl_m": values["altitude"],
                                "undulation_m": values.get("undulation_m", 0.0)},
                   "accuracy_m": {"latitude": values["latitude_accuracy_m"],
                                  "longitude": values["longitude_accuracy_m"],
                                  "altitude": values["altitude_accuracy_m"]},
                   "num_sv_used": values.get("num_sv_used"),
                   "base_station_id": values.get("base_station_id"),
                   "diff_age_s": (values["diff_age_us"] / 1_000_000
                                  if finite(values, "diff_age_us") else None)}
    elif kind == "gps_heading" and finite(values, "status_code", "true_heading_deg",
                                              "true_heading_accuracy_deg"):
        name = "SBG_ECOM_LOG_GPS1_HDT"
        decoded = {**base, "status": {"status_code": int(values["status_code"]),
                                      "baseline_valid": values.get("baseline_valid") is True},
                   "true_heading_deg": values["true_heading_deg"],
                   "true_heading_accuracy_deg": values["true_heading_accuracy_deg"],
                   "pitch_deg": values.get("pitch_deg") if finite(values, "pitch_deg") else 0.0,
                   "pitch_accuracy_deg": values.get("pitch_accuracy_deg")
                   if finite(values, "pitch_accuracy_deg") else 0.0}
    elif kind == "fusion" and finite(values, "status", "latitude", "longitude", "altitude",
                                     "ve", "vn", "vd"):
        name = "SBG_ECOM_LOG_EKF_NAV"
        status = int(values["status"])
        decoded = {**base,
                   "solution_status": {
                       "position_valid": bool(status & 0x80),
                       "velocity_valid": bool(status & 0x40),
                       "attitude_valid": bool(status & 0x10),
                       "heading_valid": bool(status & 0x20),
                       "gps1_vel_used": bool(status & 0x400),
                       "gps1_pos_used": bool(status & 0x800),
                       "gps1_hdt_used": bool(status & 0x2000)},
                   "position": {"latitude_deg": values["latitude"],
                                "longitude_deg": values["longitude"],
                                "altitude_msl_m": values["altitude"],
                                "undulation_m": values.get("undulation_m", 0.0)},
                   "velocity_ned_mps": {"north": values["vn"], "east": values["ve"],
                                        "down": values["vd"]}}
    elif kind == "quaternion" and finite(values, "status", "w", "x", "y", "z"):
        name = "SBG_ECOM_LOG_EKF_QUAT"
        status = int(values["status"])
        decoded = {**base, "solution_status": {
                   "attitude_valid": bool(status & 0x10),
                   "heading_valid": bool(status & 0x20)},
                   "quaternion": dict(zip(("q0", "q1", "q2", "q3"),
                                          (values["w"], values["x"], values["y"], values["z"]))) }
    else:
        return None
    return {"msg_name": name, "crc_ok": True, "decoded": decoded}


def convert(source: Path, target: Path) -> dict:
    with source.open(encoding="utf-8") as stream:
        prefix = stream.read(4096)
    if not re.search(r'"schema_version"\s*:\s*2\b', prefix) or not re.search(
            r'"device_type"\s*:\s*"sbg"', prefix):
        raise ValueError("Expected HND_Converter schema v2 SBG JSON")
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    counts: Counter[str] = Counter()
    count = 0
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as output:
            output.write('{"schema":"hnd-records-v2-to-frames-v1","frames":[\n')
            for record in records(source):
                frame = to_frame(record)
                if frame is None:
                    continue
                if count:
                    output.write(",\n")
                output.write(json.dumps(frame, ensure_ascii=False, separators=(",", ":")))
                counts[frame["msg_name"]] += 1
                count += 1
            output.write('\n],"summary":')
            output.write(json.dumps({"frame_count": count, "by_message": counts}, ensure_ascii=False))
            output.write("}\n")
        if not counts["SBG_ECOM_LOG_IMU_DATA"] or not counts["SBG_ECOM_LOG_GPS1_POS"] or not counts["SBG_ECOM_LOG_GPS1_HDT"]:
            raise ValueError("HND JSON lacks IMU, GPS1 position or GPS1 heading")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hnd_json", type=Path)
    parser.add_argument("frames_json", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.hnd_json, args.frames_json), ensure_ascii=False))


if __name__ == "__main__":
    main()
