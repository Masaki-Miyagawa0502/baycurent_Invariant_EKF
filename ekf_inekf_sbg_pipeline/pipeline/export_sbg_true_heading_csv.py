#!/usr/bin/env python3
"""Export SBG GPS1/GPS2 HDT true-heading samples as CSV fixtures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SBG GNSS true heading CSV.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("build/drift_queue_fixture/true_heading_input.csv"))
    args = parser.parse_args()

    document = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["seq", "stamp", "true_heading_deg", "heading_acc_deg", "pitch_deg", "pitch_acc_deg"])
        for frame in document.get("frames", []):
            if frame.get("msg_name") not in {"SBG_ECOM_LOG_GPS1_HDT", "SBG_ECOM_LOG_GPS2_HDT"}:
                continue
            if not frame.get("crc_ok", True):
                continue
            decoded = frame.get("decoded", {})
            status = decoded.get("status", {})
            if status.get("status_code") != 0 or not status.get("baseline_valid", False):
                continue
            writer.writerow(
                [
                    count,
                    f"{decoded['time_stamp_us'] * 1e-6:.9f}",
                    f"{decoded['true_heading_deg']:.17g}",
                    f"{decoded['true_heading_accuracy_deg']:.17g}",
                    f"{decoded.get('pitch_deg', 0.0):.17g}",
                    f"{decoded.get('pitch_accuracy_deg', 0.0):.17g}",
                ]
            )
            count += 1

    print(f"Wrote {args.output} ({count} true-heading rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
