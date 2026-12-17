#!/usr/bin/env python3
"""Create the same causal 100 Hz IMU stream used by online estimation."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "online"))
from records_stream import RecordsStream  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records_json", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    if not args.records_json.is_file():
        parser.error(f"Input JSON not found: {args.records_json}")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output_csv.open("w", encoding="utf-8") as output:
        output.write("seq,stamp,wx,wy,wz,ax,ay,az\n")
        for _, line in RecordsStream(args.records_json).events():
            if line.startswith("I,"):
                output.write(line[2:])
                count += 1
    if count == 0:
        args.output_csv.unlink()
        parser.error("No usable IMU records in input JSON")
    print(f"100 Hz IMU: {args.output_csv}; rows={count}", flush=True)


if __name__ == "__main__":
    main()
