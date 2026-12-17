#!/usr/bin/env python3
"""Make a compact error table and graph from per-time InEKF errors."""
import argparse
import csv
import html
import math
from pathlib import Path

ERRORS = ("position_error_e_m", "position_error_n_m", "position_error_u_m",
          "velocity_error_e_mps", "velocity_error_n_mps", "velocity_error_u_mps",
          "heading_error_deg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("errors_csv", type=Path)
    args = parser.parse_args()
    with args.errors_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(k not in reader.fieldnames for k in ("stamp", *ERRORS)):
            parser.error("Input is not an errors_by_time.csv")
        rows = list(reader)
    if not rows:
        parser.error("No comparable samples")
    output = args.errors_csv.parent
    table = output / "error_summary.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "metric", "count", "mse", "rmse"))
        for condition, subset in (("all", rows),
                                  ("gnss_fresh", [r for r in rows if r["gnss_position_missing"] == "0"]),
                                  ("gnss_missing", [r for r in rows if r["gnss_position_missing"] == "1"])):
            for key in ERRORS:
                mse = sum(float(r[key]) ** 2 for r in subset) / len(subset) if subset else math.nan
                writer.writerow((condition, key, len(subset), mse, math.sqrt(mse)))
    sampled = rows[::max(1, math.ceil(len(rows) / 1200))]
    width, height = 1180, 760
    stamps = [float(r["stamp"]) for r in sampled]
    lo_t, hi_t = min(stamps), max(stamps)
    if hi_t <= lo_t:
        hi_t = lo_t + 1
    colors = ("#2563eb", "#dc2626", "#16a34a")
    groups = (("Position error (m)", ERRORS[:3]),
              ("Velocity error (m/s)", ERRORS[3:6]),
              ("Heading error (deg)", ERRORS[6:]))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="70" y="32" font-size="22" font-family="sans-serif">SBG reference error by time</text>']
    for panel, (title, keys) in enumerate(groups):
        top = 62 + panel * 230
        bottom = top + 175
        values = [float(r[k]) for r in sampled for k in keys]
        limit = max(max(abs(v) for v in values), 1e-9) * 1.08
        svg += [f'<text x="70" y="{top+14}" font-size="16" font-family="sans-serif">{html.escape(title)}</text>',
                f'<line x1="70" y1="{top+100}" x2="1130" y2="{top+100}" stroke="#bbb"/>',
                f'<line x1="70" y1="{top+25}" x2="70" y2="{bottom}" stroke="#444"/>']
        for color, key in zip(colors, keys):
            points = " ".join(f'{70+1060*(float(r["stamp"])-lo_t)/(hi_t-lo_t):.1f},'
                              f'{top+100-75*float(r[key])/limit:.1f}' for r in sampled)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.4"/>')
        legend = "  ".join(keys)
        svg.append(f'<text x="75" y="{bottom+22}" font-size="12" font-family="sans-serif">{html.escape(legend)}</text>')
    svg.append('</svg>')
    chart = output / "errors_by_time.svg"
    chart.write_text("\n".join(svg), encoding="utf-8")
    print(f"Summary: {table}\nGraph: {chart}")


if __name__ == "__main__":
    main()
