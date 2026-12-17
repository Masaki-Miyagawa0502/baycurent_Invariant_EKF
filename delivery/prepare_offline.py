#!/usr/bin/env python3
"""Make an evaluation JSON with optional artificial GNSS outages."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "online"))
sys.path.insert(0, str(ROOT / "ekf_inekf_sbg_pipeline" / "pipeline"))
from records_stream import iter_records
from input_contract import iter_sbg_json_frames

KINDS = {"gps_position": "SBG_ECOM_LOG_GPS1_POS",
         "gps_velocity": "SBG_ECOM_LOG_GPS1_VEL",
         "gps_heading": "SBG_ECOM_LOG_GPS1_HDT"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parameters", type=Path,
                        default=ROOT / "config/offline_evaluation_parameters.json")
    args = parser.parse_args()
    config = json.loads(args.parameters.read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
    if set(config) != {"outage_intervals_elapsed_s", "drop_channels"}:
        parser.error("Accuracy settings have unexpected keys")
    intervals = config["outage_intervals_elapsed_s"]
    if not isinstance(intervals, list) or any(
            not isinstance(v, list) or len(v) != 2
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in v)
            or v[0] < 0 or v[1] <= v[0] for v in intervals):
        parser.error("Outage intervals must be [start_elapsed_s, end_elapsed_s] pairs")
    channels = config["drop_channels"]
    if not isinstance(channels, list) or not channels or not set(channels) <= set(KINDS):
        parser.error(f"drop_channels must be among {list(KINDS)}")
    with args.input.open(encoding="utf-8") as source:
        prefix = source.read(8192)
    records = '"records"' in prefix and '"schema_version"' in prefix
    if records:
        iterator, key = iter_records(args.input), "records"
        matched = set(channels)
    elif '"frames"' in prefix:
        iterator, key = iter_sbg_json_frames(args.input), "frames"
        matched = {KINDS[k] for k in channels}
    else:
        parser.error("Input must be HND SBG records v2 or SBG frames JSON")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.input.resolve():
        parser.error("Output must differ from input")
    first_us = previous_us = wraps = None
    total = removed = 0
    with args.output.open("w", encoding="utf-8") as stream:
        stream.write('{"schema_version":2,"device_type":"sbg","records":[' if records
                     else '{"schema":"frames","frames":[')
        written = 0
        for item in iterator:
            values = item.get("values", {}) if records else item.get("decoded", {})
            stamp = values.get("device_timestamp_us" if records else "time_stamp_us")
            if isinstance(stamp, int):
                if first_us is None:
                    first_us, previous_us, wraps = stamp, stamp, 0
                if records and previous_us - stamp > 2**31:
                    wraps += 2**32
                previous_us = stamp
                elapsed = (stamp + wraps - first_us) / 1e6
            else:
                elapsed = None
            channel = item.get("kind" if records else "msg_name")
            drop = (channel in matched and elapsed is not None and
                    any(start <= elapsed < end for start, end in intervals))
            total += 1
            if drop:
                removed += 1
                continue
            if written:
                stream.write(",")
            json.dump(item, stream, ensure_ascii=False, separators=(",", ":"))
            written += 1
        stream.write("]}\n")
    if first_us is None:
        raise ValueError("Input has no sensor timestamps")
    report = {"source_json": str(args.input), "prepared_json": str(args.output),
              "first_sensor_stamp_s": first_us / 1e6,
              "outage_intervals_elapsed_s": intervals, "drop_channels": channels,
              "input_records": total, "removed_gnss_records": removed,
              "output_records": written}
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
