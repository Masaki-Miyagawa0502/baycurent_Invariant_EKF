#!/usr/bin/env python3
"""Compare per-time reference errors for InEKF with and without LSTM."""
import argparse
import csv
import html
import math
from pathlib import Path

METRICS = {
    "position_horizontal_m": ("position_error_e_m", "position_error_n_m"),
    "position_3d_m": ("position_error_e_m", "position_error_n_m", "position_error_u_m"),
    "velocity_horizontal_mps": ("velocity_error_e_mps", "velocity_error_n_mps"),
    "velocity_3d_mps": ("velocity_error_e_mps", "velocity_error_n_mps", "velocity_error_u_mps"),
    "heading_deg": ("heading_error_deg",),
}


def read(path: Path) -> dict[float, dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {round(float(row["stamp"]), 6): row for row in csv.DictReader(stream)}


def rmse(rows: list[dict], fields: tuple[str, ...]) -> float:
    return math.sqrt(sum(sum(float(r[k]) ** 2 for k in fields) for r in rows) / len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("without_lstm", type=Path)
    parser.add_argument("with_lstm", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    baseline, selected = read(args.without_lstm), read(args.with_lstm)
    common = sorted(baseline.keys() & selected.keys())
    if not common:
        parser.error("No matching timestamps")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = args.output_dir / "lstm_comparison.csv"
    output = []
    for condition in ("all", "gnss_fresh", "gnss_missing"):
        stamps = [t for t in common if condition == "all" or
                  (selected[t]["gnss_position_missing"] == ("0" if condition == "gnss_fresh" else "1"))]
        if not stamps:
            continue
        for metric, fields in METRICS.items():
            before = rmse([baseline[t] for t in stamps], fields)
            after = rmse([selected[t] for t in stamps], fields)
            output.append((condition, len(stamps), metric, "deg" if metric == "heading_deg"
                           else "m/s" if metric.startswith("velocity") else "m",
                           before, after, 100 * (after - before) / before if before else math.nan))
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "count", "metric", "unit", "without_lstm",
                         "with_lstm", "change_percent"))
        writer.writerows(output)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="650" viewBox="0 0 1000 650">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="40" y="35" font-size="22" font-family="sans-serif">InEKF reference error: without / with LSTM</text>']
    for i, row in enumerate(output[:15]):
        condition, _, metric, unit, before, after, _ = row
        y = 70 + i * 37
        scale = 340 / max(before, after, 1e-9)
        label = html.escape(f"{condition} {metric} ({unit})")
        svg += [f'<text x="15" y="{y+15}" font-size="11" font-family="sans-serif">{label}</text>',
                f'<rect x="390" y="{y}" width="{before*scale:.1f}" height="12" fill="#64748b"/>',
                f'<rect x="390" y="{y+14}" width="{after*scale:.1f}" height="12" fill="#2563eb"/>',
                f'<text x="750" y="{y+12}" font-size="11" font-family="sans-serif">{before:.4g} → {after:.4g}</text>']
    svg.append('</svg>')
    graph = args.output_dir / "lstm_comparison.svg"
    graph.write_text("\n".join(svg), encoding="utf-8")
    print(f"Comparison: {table}\nGraph: {graph}")


if __name__ == "__main__":
    main()
