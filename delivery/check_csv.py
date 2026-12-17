#!/usr/bin/env python3
"""Check the fixed delivery CSV headers and basic row constraints."""

import argparse
import csv
import math
from pathlib import Path


SCHEMAS = {
    "imu": "seq,stamp,wx,wy,wz,ax,ay,az",
    "online": "stamp,x_east_m,y_north_m,z_up_m,vx_east_mps,vy_north_mps,vz_up_mps,heading_deg,gnss_position_status,gnss_position_missing,lstm_active,lstm_applied,lstm_stamp,dp_e_m,dp_n_m,dp_u_m,dv_e_mps,dv_n_mps,dv_u_mps,lstm_position_std_m,lstm_velocity_std_mps,gnss_hdt_status,gnss_hdt_missing,gnss_status",
    "accuracy": "turn,start_s,end_s,metric,unit,without_lstm,with_lstm,change_percent",
}
TEXT = {"gnss_position_status", "gnss_hdt_status", "gnss_status", "metric", "unit", "turn"}
OPTIONAL = {"lstm_stamp", "lstm_position_std_m", "lstm_velocity_std_mps"}


def check(path: Path, schema: str) -> int:
    fields = SCHEMAS[schema].split(",")
    count = 0
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != fields:
            raise ValueError(f"CSV header mismatch: expected {SCHEMAS[schema]}")
        previous = None
        for number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"line {number}: column count mismatch")
            for field, value in row.items():
                if field in TEXT:
                    if not value:
                        raise ValueError(f"line {number}: empty {field}")
                elif value or field not in OPTIONAL:
                    if not value or not math.isfinite(float(value)):
                        raise ValueError(f"line {number}: invalid {field}")
            if schema == "online":
                position = row["gnss_position_status"]
                hdt = row["gnss_hdt_status"]
                if position not in {"fresh", "invalid", "missing"} or hdt not in {"fresh", "invalid", "missing"}:
                    raise ValueError(f"line {number}: invalid GNSS channel status")
                if (row["gnss_position_missing"] != str(int(position != "fresh")) or
                        row["gnss_hdt_missing"] != str(int(hdt != "fresh"))):
                    raise ValueError(f"line {number}: GNSS status and flags disagree")
                combined = ("normal" if position == hdt == "fresh" else
                            "outage" if position != "fresh" and hdt != "fresh" else "degraded")
                if row["gnss_status"] != combined:
                    raise ValueError(f"line {number}: combined GNSS status disagrees")
            if schema != "accuracy":
                stamp = float(row["stamp"])
                if previous is not None and stamp < previous:
                    raise ValueError(f"line {number}: timestamp decreased")
                previous = stamp
            count += 1
    if count == 0:
        raise ValueError("CSV has no data rows")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schema", choices=SCHEMAS)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    print(f"OK {args.schema}: {check(args.csv_file, args.schema)} rows")


if __name__ == "__main__":
    main()
