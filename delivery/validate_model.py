#!/usr/bin/env python3
"""Compare a selected LSTM model with labeled voyage CSVs and export MSE."""
import argparse
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ekf_inekf_sbg_pipeline" / "pipeline"))
from l07_model import load_bundle

INPUTS = ("wx", "wy", "wz", "ax", "ay", "az")
TARGETS = ("dp_e", "dp_n", "dp_u", "dv_e", "dv_n", "dv_u")


def resolve_data(value: str, manifest: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if value.replace("\\", "/").startswith("ekf_inekf_sbg_pipeline/"):
        return ROOT / value
    return manifest.parent / value


def csv_rows(path: Path, fields: tuple[str, ...]) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(k not in reader.fieldnames for k in ("stamp", *fields)):
            raise ValueError(f"Missing columns in {path}: {fields}")
        return list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--split", choices=("train", "valid", "test", "all"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.model is None:
        selected = (ROOT / "config/active_model.txt").read_text(encoding="utf-8").strip()
        args.model = ROOT / selected
    bundle = load_bundle(args.model)
    model, input_norm, target_norm, model_manifest = bundle
    model.eval()
    torch.set_num_threads(1)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if dataset.get("schema") != "l07-labeled-voyages-v1":
        parser.error("Dataset must use l07-labeled-voyages-v1")
    if dataset.get("model_output_frame") != model_manifest.get("output_frame"):
        parser.error("Dataset and model output frames differ")
    entries = [v for v in dataset["voyages"] if args.split == "all" or v["split"] == args.split]
    if not entries:
        parser.error(f"No voyages in split: {args.split}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("voyage", "split", "stamp", *[f"teacher_{k}" for k in TARGETS],
                         *[f"predicted_{k}" for k in TARGETS],
                         *[f"squared_error_{k}" for k in TARGETS], "mse_six_axes"))
        for entry in entries:
            imu = csv_rows(resolve_data(entry["imu_csv"], args.dataset), INPUTS)
            labels = csv_rows(resolve_data(entry["label_csv"], args.dataset), TARGETS)
            stamps = [float(r["stamp"]) for r in imu]
            features = torch.tensor([[float(r[k]) for k in INPUTS] for r in imu], dtype=torch.float32)
            windows, accepted = [], []
            for label in labels:
                stamp = float(label["stamp"])
                last = bisect_right(stamps, stamp) - 1
                first = last - model.config.window_samples + 1
                if first < 0 or stamp - stamps[last] > model.config.allowed_imu_age_s + 1e-9:
                    continue
                period = 1 / model.config.sample_rate_hz
                if any(abs(stamps[i] - stamps[i-1] - period) >
                       model.config.sample_period_tolerance * period + 1e-8
                       for i in range(first+1, last+1)):
                    continue
                windows.append(features[first:last+1])
                accepted.append(label)
            if not accepted:
                raise ValueError(f"No valid causal windows for {entry['id']}")
            sums = [0.0] * 6
            for start in range(0, len(windows), 128):
                with torch.inference_mode():
                    batch = torch.stack(windows[start:start+128])
                    predictions = target_norm.inverse(model(input_norm.transform(batch))).tolist()
                for label, predicted in zip(accepted[start:start+128], predictions):
                    teacher = [float(label[k]) for k in TARGETS]
                    squared = [(a-b)**2 for a, b in zip(predicted, teacher)]
                    if not all(math.isfinite(v) for v in squared):
                        raise ValueError("Nonfinite validation result")
                    sums = [a+b for a, b in zip(sums, squared)]
                    writer.writerow((entry["id"], entry["split"], label["stamp"],
                                     *teacher, *predicted, *squared, sum(squared)/6))
            summary.append((entry["id"], entry["split"], len(accepted),
                            *[v/len(accepted) for v in sums], sum(sums)/(6*len(accepted))))
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("voyage", "split", "count", *[f"mse_{k}" for k in TARGETS], "mse_six_axes"))
        writer.writerows(summary)
    print(f"Per-time MSE: {args.output}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
