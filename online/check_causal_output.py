#!/usr/bin/env python3
"""Check the fixed 30 Hz output clock and correction timestamp ordering."""
import csv
from pathlib import Path
import sys


def main(path):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    if not rows:
        raise ValueError("No output rows")
    stamps = [float(row["stamp"]) for row in rows]
    start = stamps[0]
    for index, stamp in enumerate(stamps):
        expected = start + index / 30.0
        if abs(stamp - expected) > 1.1e-6:
            raise ValueError(f"Row {index}: output stamp {stamp} != 30 Hz target {expected}")
        row = rows[index]
        if row["lstm_applied"] == "1":
            correction_stamp = float(row["lstm_stamp"])
            if correction_stamp > stamp + 1.1e-6:
                raise ValueError(f"Row {index}: future LSTM correction")
    applied = sum(row["lstm_applied"] == "1" for row in rows)
    print(f"rows={len(rows)} duration_s={stamps[-1]-start:.3f} "
          f"fixed_30hz=yes lstm_applied_rows={applied}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
