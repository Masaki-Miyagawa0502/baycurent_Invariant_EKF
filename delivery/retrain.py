#!/usr/bin/env python3
"""Retrain the adopted 100 Hz model from a portable copy of its dataset manifest."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "ekf_inekf_sbg_pipeline" / "pipeline"
SOURCE = ROOT / "ekf_inekf_sbg_pipeline/output/l06_final_butter2_fc30_100hz_frd_cnn64_128_variational20_lr1e4_seed7_epoch57_20261105/dataset.json"
DEFAULT_PARAMETERS = ROOT / "config" / "lstm_parameters.json"


def portable_path(value: str, dataset_dir: Path, target_dir: Path) -> str:
    candidate = Path(value)
    if candidate.is_absolute():
        source = candidate.resolve()
    elif value.replace("\\", "/").startswith("ekf_inekf_sbg_pipeline/"):
        source = (ROOT / value).resolve()
    else:
        source = (dataset_dir / value).resolve()
    if not source.is_relative_to(ROOT) or not source.is_file():
        raise FileNotFoundError(source)
    return os.path.relpath(source, target_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--dataset", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory; existing model will never be overwritten")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Validate source paths and write the portable dataset without training")
    args = parser.parse_args()
    try:
        settings = json.loads(args.parameters.read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
        if not isinstance(settings, dict) or set(settings) != {"model", "training", "online"}:
            raise ValueError("LSTM settings require model, training and online sections")
        training = settings["training"]
        if not isinstance(training, dict) or set(training) != {
                "epochs", "batch_size", "learning_rate", "seed", "gradient_clip_norm"}:
            raise ValueError("Unexpected LSTM training parameter")
        if (any(type(training[key]) is not int or training[key] <= 0
                for key in ("epochs", "batch_size"))
                or type(training["seed"]) is not int or training["seed"] < 0
                or any(type(training[key]) not in (int, float)
                       or not math.isfinite(training[key]) or training[key] <= 0
                       for key in ("learning_rate", "gradient_clip_norm"))):
            raise ValueError("Invalid LSTM training parameter")
        online = settings["online"]
        if (not isinstance(online, dict) or set(online) != {"lstm_correction_period_s"}
                or type(online["lstm_correction_period_s"]) not in (int, float)
                or not math.isfinite(online["lstm_correction_period_s"])
                or online["lstm_correction_period_s"] <= 0):
            raise ValueError("Invalid LSTM online parameter")
        sys.path.insert(0, str(PIPELINE))
        from l07_model import L07Config
        model_settings = settings["model"]
        if not isinstance(model_settings, dict) or set(model_settings) != set(L07Config.__dataclass_fields__):
            raise ValueError("LSTM model settings must contain every L07Config field")
        model_config = L07Config(**model_settings)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Invalid parameter file {args.parameters}: {exc}")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if (dataset.get("schema") != "l07-labeled-voyages-v1"
            or not dataset.get("voyages")
            or any(v.get("split") != "train" for v in dataset["voyages"])):
        parser.error("Expected a nonempty training-only l07-labeled-voyages-v1 dataset")
    if model_config.sample_rate_hz != dataset["model_config"]["sample_rate_hz"]:
        parser.error("sample_rate_hz differs from the bundled CSV; regenerate training data first")
    dataset["model_config"] = asdict(model_config)
    dataset["input_normalization_window_seconds"] = model_config.window_seconds
    for voyage in dataset["voyages"]:
        for key in ("imu_csv", "label_csv"):
            voyage[key] = portable_path(voyage[key], args.dataset.resolve().parent, output)
    dataset_path = output / "dataset.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.prepare_only:
        print(json.dumps({"dataset": str(dataset_path),
                          "voyages": len(dataset["voyages"])}, ensure_ascii=False))
        return
    from l06_final_train_20261104 import train_final
    result = train_final(dataset_path, output / "model", output, **training)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
