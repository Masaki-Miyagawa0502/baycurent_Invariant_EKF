#!/usr/bin/env python3
"""Summarize recorded sensor timestamp intervals in HND records JSON."""
import json
from pathlib import Path
import sys


def main(path):
    names = ("imu", "gps_position", "gps_heading")
    previous = {}
    intervals = {name: [] for name in names}
    counts = {name: 0 for name in names}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip().rstrip(",")
            if not line.startswith('{"kind":'):
                continue
            record = json.loads(line)
            name = record["kind"]
            if name not in intervals:
                continue
            stamp = record["values"].get("device_timestamp_us")
            if stamp is None:
                continue
            counts[name] += 1
            if name in previous:
                intervals[name].append((stamp - previous[name]) / 1000)
            previous[name] = stamp
    for name in names:
        values = sorted(intervals[name])
        if not values:
            continue
        p = lambda q: values[int(q * (len(values) - 1))]
        print(f"{name}: count={counts[name]} interval_ms "
              f"min={values[0]:.3f} median={p(.5):.3f} "
              f"p95={p(.95):.3f} p99={p(.99):.3f} max={values[-1]:.3f} "
              f"nonpositive={sum(x <= 0 for x in values)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
