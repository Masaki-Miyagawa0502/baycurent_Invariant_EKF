#!/usr/bin/env python3
"""Replay an IMU CSV through the exact L03 causal CEEMD specification."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from i03_interface import IMU_COLUMNS, IMU_FEATURES, ImuSample, sha256
from l04_ceemd import AXES, CeemdConfig, CausalCeemdDenoiser


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "output/20260728_loop_1/input/imu_queue_input.csv"
DEFAULT_OUTPUT = ROOT / "output/20260728_loop_1/l04_ceemd"


def _percentile(values: list[float], percent: int) -> float | None:
    return float(np.percentile(values, percent)) if values else None


def _plot(rows: list[dict], path: Path, sample_rate_hz: float) -> None:
    if not rows:
        return
    stamps = np.asarray([row["stamp"] for row in rows])
    t = stamps - stamps[0]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
    for axis, channel, unit in ((axes[0], "wz", "rad/s"), (axes[1], "ax", "m/s²")):
        axis.plot(t, [r[f"raw_{channel}"] for r in rows], lw=0.8, color="#6d7783", label="SBG input")
        axis.plot(t, [r[f"out_{channel}"] for r in rows], lw=0.9, color="#bc5b17", label="L04 output")
        active_t = [r["stamp"] - stamps[0] for r in rows if r[f"status_{channel}"] == "ACTIVE"]
        active_y = [r[f"out_{channel}"] for r in rows if r[f"status_{channel}"] == "ACTIVE"]
        axis.scatter(active_t, active_y, s=10, color="#b92d36", zorder=3, label="ACTIVE")
        axis.set(ylabel=f"{channel} [{unit}]")
        axis.grid(alpha=0.22)
    axes[0].legend(loc="best", fontsize=8)
    axes[2].plot(t, [r["elapsed_ms"] for r in rows], lw=0.8, color="#285e99")
    interval_ms = 1000 / sample_rate_hz
    axes[2].axhline(interval_ms, color="#b92d36", ls="--", lw=0.8,
                    label=f"{sample_rate_hz:g} Hz interval: {interval_ms:g} ms")
    axes[2].set(xlabel="Time from replay start [s]", ylabel="Processing [ms]")
    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].grid(alpha=0.22)
    fig.suptitle("L04 causal CEEMD: input, output and processing time (replayed segment)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def replay(input_path: Path, output_dir: Path, start_index: int = 0,
           max_samples: int | None = None, sample_rate_hz: float = 200.0,
           config: CeemdConfig | None = None) -> dict:
    if start_index < 0 or (max_samples is not None and max_samples < 1):
        raise ValueError("start_index must be non-negative and max_samples positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = config or CeemdConfig(sample_rate_hz=sample_rate_hz)
    processor = CausalCeemdDenoiser(config)
    output_path = output_dir / "L04_denoised_imu.csv"
    diagnostics_path = output_dir / "L04_diagnostics.csv"
    figure_path = output_dir / "L04_replay_timeseries.png"
    plot_rows = []
    statuses: Counter[str] = Counter()
    axis_statuses: dict[str, Counter[str]] = {a: Counter() for a in AXES}
    processing_ms = []
    reconstruction_max = 0.0
    count = 0
    rejected = 0

    diag_fields = ["seq", "stamp", "status", "elapsed_ms", "reason"]
    for name in AXES:
        diag_fields += [f"{name}_status", f"{name}_imfs", f"{name}_q",
                        f"{name}_reconstruction_error", f"{name}_error"]
    with input_path.open(newline="", encoding="utf-8") as source, \
         output_path.open("w", newline="", encoding="utf-8") as out, \
         diagnostics_path.open("w", newline="", encoding="utf-8") as diagnostics:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != IMU_COLUMNS:
            raise ValueError("input CSV differs from I03 IMU columns")
        out_writer = csv.writer(out)
        out_writer.writerow(IMU_COLUMNS)
        diag_writer = csv.DictWriter(diagnostics, fieldnames=diag_fields)
        diag_writer.writeheader()
        for index, row in enumerate(reader):
            if index < start_index:
                continue
            if max_samples is not None and count >= max_samples:
                break
            sample = ImuSample(float(row["stamp"]), tuple(float(row[k]) for k in IMU_FEATURES))
            result = processor.process(sample)
            statuses[result.status] += 1
            diag = {"seq": row["seq"], "stamp": row["stamp"], "status": result.status,
                    "elapsed_ms": f"{result.elapsed_ms:.9f}", "reason": result.reason or ""}
            for name in AXES:
                axis = result.axes.get(name)
                if axis is None:
                    continue
                axis_statuses[name][axis.status] += 1
                diag.update({f"{name}_status": axis.status, f"{name}_imfs": axis.imf_count,
                             f"{name}_q": axis.first_correlated_rank,
                             f"{name}_reconstruction_error": axis.reconstruction_error,
                             f"{name}_error": axis.error or ""})
                if axis.reconstruction_error is not None:
                    reconstruction_max = max(reconstruction_max, axis.reconstruction_error)
            diag_writer.writerow(diag)
            if result.output is None:
                rejected += 1
            else:
                out_writer.writerow([row["seq"], row["stamp"],
                                     *(f"{value:.17g}" for value in result.output.values)])
                if result.status in ("ACTIVE", "AXIS_BYPASS"):
                    processing_ms.append(result.elapsed_ms)
                plot_row = {"stamp": sample.stamp_s, "elapsed_ms": result.elapsed_ms}
                for name, raw, processed in zip(AXES, sample.values, result.output.values):
                    plot_row[f"raw_{name}"] = raw
                    plot_row[f"out_{name}"] = processed
                    plot_row[f"status_{name}"] = result.axes[name].status
                if len(plot_rows) < 5000 or count % 100 == 0:
                    plot_rows.append(plot_row)
            count += 1

    _plot(plot_rows, figure_path, config.sample_rate_hz)
    packages = {name: importlib.metadata.version(name)
                for name in ("EMD-signal", "PyWavelets", "numpy", "scipy")}
    report = {
        "spec_id": config.spec_id, "settings_sha256": config.sha256,
        "config": asdict(config), "dependencies": packages,
        "input": str(input_path), "input_sha256": sha256(input_path),
        "start_index": start_index, "max_samples": max_samples,
        "scope": "full input" if start_index == 0 and max_samples is None else "partial input",
        "input_rows_processed": count, "output_rows": count - rejected,
        "rejected_rows": rejected, "status_counts": dict(statuses),
        "axis_status_counts": {key: dict(value) for key, value in axis_statuses.items()},
        "max_reconstruction_error": reconstruction_max,
        "processing_ms": {
            "count": len(processing_ms),
            "mean": statistics.mean(processing_ms) if processing_ms else None,
            "median": statistics.median(processing_ms) if processing_ms else None,
            "p95": _percentile(processing_ms, 95), "p99": _percentile(processing_ms, 99),
            "max": max(processing_ms) if processing_ms else None,
            "over_5ms_fraction": (sum(value > 5 for value in processing_ms) / len(processing_ms))
                                 if processing_ms else None,
        },
        "outputs": [str(output_path), str(diagnostics_path), str(figure_path)],
        "figure_sampling": "first 5000 accepted rows, then every 100th row",
    }
    manifest = output_dir / "L04_manifest.json"
    manifest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest), "scope": report["scope"],
                      "rows": count, "statuses": dict(statuses),
                      "mean_ms": report["processing_ms"]["mean"]}, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--parameters", type=Path,
                        default=Path(__file__).resolve().parents[2] / "config" / "ceemd_parameters.json",
                        help="CEEMD JSON parameter file")
    args = parser.parse_args()
    try:
        values = json.loads(args.parameters.read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
        if not isinstance(values, dict) or set(values) - set(CeemdConfig.__dataclass_fields__):
            parser.error("Unknown CEEMD parameter")
        config = CeemdConfig(**values)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Invalid CEEMD parameter file: {exc}")
    replay(args.input, args.output, args.start_index, args.max_samples,
           config=config)


if __name__ == "__main__":
    main()
