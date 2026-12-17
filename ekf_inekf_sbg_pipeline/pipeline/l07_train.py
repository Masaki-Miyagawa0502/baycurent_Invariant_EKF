#!/usr/bin/env python3
"""Train the L07 CNN + LSTM on voyage-separated, explicitly labeled data.

Dataset JSON example is documented in L07_CNN_LSTM_IMPLEMENTATION.md. The script
never invents teacher values from GNSS or an uncorrected inertial trajectory.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

import torch
from torch.utils.data import DataLoader, Dataset

from i03_interface import (IMU_FEATURES, IMU_FRAME, IMU_UNITS,
                           PREDICTION_FIELDS, PREDICTION_UNITS, STATE_FRAME)
from l07_model import (BODY_OUTPUT_SIGN, LABEL_COLUMNS, NAV_IMU_FRAME,
                       TARGET_SIGN, CnnLstm6, L07Config, Standardizer,
                       save_bundle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path, fields: tuple[str, ...]) -> tuple[list[float], torch.Tensor]:
    stamps: list[float] = []
    vectors: list[list[float]] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(("stamp", *fields)).issubset(reader.fieldnames):
            raise ValueError(f"{path}: required columns are stamp,{','.join(fields)}")
        for row in reader:
            stamp = float(row["stamp"])
            vector = [float(row[name]) for name in fields]
            if not math.isfinite(stamp) or any(not math.isfinite(x) for x in vector):
                raise ValueError(f"{path}: non-finite value")
            if stamps and stamp <= stamps[-1]:
                raise ValueError(f"{path}: timestamps must strictly increase")
            stamps.append(stamp)
            vectors.append(vector)
    if not stamps:
        raise ValueError(f"{path}: empty CSV")
    return stamps, torch.tensor(vectors, dtype=torch.float32)


def _read_voyage(entry: dict, base: Path, config: L07Config,
                 label_rate_hz: float) -> dict:
    imu_path = (base / entry["imu_csv"]).resolve()
    label_path = (base / entry["label_csv"]).resolve()
    imu_stamps, imu = _read_csv(imu_path, IMU_FEATURES)
    label_stamps, labels = _read_csv(label_path, LABEL_COLUMNS[1:])
    if len(label_stamps) > 1:
        observed_period = statistics.median(b - a for a, b in zip(label_stamps, label_stamps[1:]))
        if abs(observed_period - 1 / label_rate_hz) > 0.20 / label_rate_hz:
            raise ValueError(f"{entry['id']}: label cadence differs from declared rate")
    period = 1.0 / config.sample_rate_hz
    bad_prefix = [0]
    for left, right in zip(imu_stamps, imu_stamps[1:]):
        bad = abs(right - left - period) > config.sample_period_tolerance * period + 1e-8
        bad_prefix.append(bad_prefix[-1] + int(bad))
    starts, targets = [], []
    skipped_start = 0
    skipped_gap = 0
    skipped_stale = 0
    for stamp, target in zip(label_stamps, labels):
        last = bisect_right(imu_stamps, stamp) - 1
        first = last - config.window_samples + 1
        if first < 0 and stamp < imu_stamps[0] + config.window_seconds:
            skipped_start += 1
            continue
        if first < 0 or last < 0 or stamp - imu_stamps[last] > config.allowed_imu_age_s + 1e-9:
            skipped_stale += 1
            continue
        if bad_prefix[last] != bad_prefix[first]:
            skipped_gap += 1
            continue
        starts.append(first)
        targets.append(target)
    if not starts:
        raise ValueError(f"{entry['id']}: no usable labeled windows")
    return {
        "id": entry["id"], "split": entry["split"],
        "imu": imu, "starts": starts,
        "targets": torch.stack(targets), "skipped_start": skipped_start,
        "skipped_gap": skipped_gap, "skipped_stale": skipped_stale,
        "imu_csv": str(imu_path), "label_csv": str(label_path),
        "imu_sha256": _sha256(imu_path), "label_sha256": _sha256(label_path),
    }


class VoyageDataset(Dataset):
    """Materialize only one window per requested item, not every overlap."""

    def __init__(self, voyages: list[dict], config: L07Config,
                 input_norm: Standardizer, target_norm: Standardizer):
        self.config = config
        self.voyages = voyages
        self.scaled_imu = [input_norm.transform(v["imu"]) for v in voyages]
        self.scaled_targets = [target_norm.transform(v["targets"]) for v in voyages]
        self.locations = [(index, row) for index, voyage in enumerate(voyages)
                          for row in range(len(voyage["starts"]))]

    def __len__(self) -> int:
        return len(self.locations)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        voyage_index, row = self.locations[index]
        first = self.voyages[voyage_index]["starts"][row]
        return (self.scaled_imu[voyage_index][first:first + self.config.window_samples],
                self.scaled_targets[voyage_index][row])


def _prepare(dataset_path: Path, *, include_test: bool = False,
             require_valid: bool = True
             ) -> tuple[L07Config, dict, list[dict]]:
    manifest = json.loads(dataset_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "l07-labeled-voyages-v1":
        raise ValueError("dataset schema must be l07-labeled-voyages-v1")
    if not str(manifest.get("target_definition", "")).strip():
        raise ValueError("target_definition must describe the reference and pre-update state")
    if manifest.get("target_sign") != TARGET_SIGN:
        raise ValueError(f"target_sign must be {TARGET_SIGN}")
    if manifest.get("label_rate_hz") not in (5, 30):
        raise ValueError("label_rate_hz must be 5 or 30 for the planned comparison")
    config = L07Config(**manifest.get("model_config", {}))
    entries = manifest.get("voyages", [])
    if not entries or len({entry["id"] for entry in entries}) != len(entries):
        raise ValueError("voyage IDs must be nonempty and unique")
    splits = {entry["split"] for entry in entries}
    required_splits = {"train", "valid"} if require_valid else {"train"}
    if not required_splits.issubset(splits) or not splits.issubset({"train", "valid", "test"}):
        requirement = ("separate train and valid voyages are required"
                       if require_valid else "a train voyage is required")
        raise ValueError(f"{requirement}; test is optional")
    voyages = [_read_voyage(entry, dataset_path.parent, config, manifest["label_rate_hz"])
               for entry in entries if include_test or entry["split"] != "test"]
    return config, manifest, voyages


def train(dataset_path: Path, output_dir: Path, *, epochs: int = 30,
          batch_size: int = 64, learning_rate: float = 1e-3,
          patience: int = 5, seed: int = 7,
          evaluate_test: bool = False,
          record_epoch_rmse: bool = False,
          update_log_csv: Path | None = None,
          device: str = "auto") -> dict:
    if min(epochs, batch_size, patience) <= 0 or learning_rate <= 0:
        raise ValueError("training settings must be positive")
    if device not in ("auto", "cpu", "cuda", "directml"):
        raise ValueError("device must be auto, cpu, cuda, or directml")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device == "directml":
        try:
            import torch_directml
        except ImportError as error:
            raise ValueError("DirectML requires the torch-directml package") from error
        train_device = torch_directml.device()
    else:
        train_device = torch.device("cuda" if device == "cuda" or
                                    (device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    random.seed(seed)
    config, dataset_manifest, voyages = _prepare(dataset_path,
                                                 include_test=evaluate_test)
    grouped = {
        split: [voyage for voyage in voyages if voyage["split"] == split]
        for split in ("train", "valid", "test")
    }
    # Fit on Train voyages only. Valid/Test values never enter either scaler.
    input_normalization = dataset_manifest.get("input_normalization", "all_train_imu")
    norm_window_seconds = dataset_manifest.get("input_normalization_window_seconds",
                                               config.window_seconds)
    norm_window_samples = round(norm_window_seconds * config.sample_rate_hz)
    if norm_window_seconds <= 0 or abs(norm_window_seconds * config.sample_rate_hz - norm_window_samples) > 1e-8:
        raise ValueError("input_normalization_window_seconds must yield positive integral samples")
    if input_normalization == "selected_train_windows_only":
        selected_imu = []
        for voyage in grouped["train"]:
            used = torch.zeros(len(voyage["imu"]), dtype=torch.bool)
            for first in voyage["starts"]:
                last = first + config.window_samples - 1
                norm_first = last - norm_window_samples + 1
                if norm_first < 0:
                    raise ValueError(f"{voyage['id']}: insufficient input normalization history")
                used[norm_first:last + 1] = True
            selected_imu.append(voyage["imu"][used])
        input_norm = Standardizer.fit(torch.cat(selected_imu))
    elif input_normalization == "all_train_imu":
        input_norm = Standardizer.fit(torch.cat([v["imu"] for v in grouped["train"]]))
    else:
        raise ValueError(f"unknown input_normalization: {input_normalization}")
    target_norm = Standardizer.fit(torch.cat([v["targets"] for v in grouped["train"]]))

    datasets = {split: VoyageDataset(grouped[split], config, input_norm, target_norm)
                for split in ("train", "valid")}
    if grouped["test"] and evaluate_test:
        datasets["test"] = VoyageDataset(grouped["test"], config, input_norm, target_norm)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(datasets["train"], batch_size=batch_size,
                              shuffle=True, generator=generator,
                              pin_memory=train_device.type == "cuda")
    train_eval_loader = (DataLoader(datasets["train"], batch_size=batch_size)
                         if record_epoch_rmse else None)
    valid_loader = DataLoader(datasets["valid"], batch_size=batch_size)
    test_loader = (DataLoader(datasets["test"], batch_size=batch_size)
                   if "test" in datasets else None)
    model = CnnLstm6(config).to(train_device)
    # Validation and best-weight selection stay on CPU even when training uses CUDA.
    eval_model = CnnLstm6(config) if train_device.type != "cpu" else model
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 foreach=False if train_device.type == "privateuseone" else None)
    best_state = None
    best_valid = math.inf
    stale = 0
    history = []
    update_rows = [] if update_log_csv is not None else None
    update_count = 0
    examples_seen = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=train_device)
        for batch_in_epoch, (batch_x, batch_y) in enumerate(train_loader, start=1):
            batch_x = batch_x.to(train_device, non_blocking=True)
            batch_y = batch_y.to(train_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(batch_x) - batch_y) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.detach() * len(batch_x)
            if update_rows is not None:
                batch_mse = float(loss.detach())
                update_count += 1
                examples_seen += len(batch_x)
                update_rows.append({"update": update_count, "epoch": epoch,
                                    "batch_in_epoch": batch_in_epoch,
                                    "examples_seen": examples_seen,
                                    "batch_examples": len(batch_x),
                                    "batch_mse_scaled_before_update": batch_mse})
        if eval_model is not model:
            eval_model.load_state_dict({key: value.detach().cpu()
                                        for key, value in model.state_dict().items()})
        eval_model.eval()
        with torch.inference_mode():
            valid_squared = 0.0
            valid_position_squared = valid_velocity_squared = 0.0
            for batch_x, batch_y in valid_loader:
                error = eval_model(batch_x) - batch_y
                valid_squared += float(torch.sum(error ** 2))
                if record_epoch_rmse:
                    physical = error * error.new_tensor(target_norm.scale)
                    valid_position_squared += float(torch.sum(physical[:, :2] ** 2))
                    valid_velocity_squared += float(torch.sum(physical[:, 3:5] ** 2))
            valid_loss = valid_squared / (len(datasets["valid"]) * 6)
            row = {"epoch": epoch,
                   "train_mse_scaled": float(total_loss) / len(datasets["train"]),
                   "valid_mse_scaled": valid_loss}
            if record_epoch_rmse:
                row["valid_position_rmse_m"] = math.sqrt(
                    valid_position_squared / len(datasets["valid"]))
                row["valid_velocity_rmse_mps"] = math.sqrt(
                    valid_velocity_squared / len(datasets["valid"]))
                train_squared = train_position_squared = train_velocity_squared = 0.0
                for batch_x, batch_y in train_eval_loader:
                    error = eval_model(batch_x) - batch_y
                    train_squared += float(torch.sum(error ** 2))
                    physical = error * error.new_tensor(target_norm.scale)
                    train_position_squared += float(torch.sum(physical[:, :2] ** 2))
                    train_velocity_squared += float(torch.sum(physical[:, 3:5] ** 2))
                row["train_eval_mse_scaled"] = train_squared / (len(datasets["train"]) * 6)
                row["train_position_rmse_m"] = math.sqrt(
                    train_position_squared / len(datasets["train"]))
                row["train_velocity_rmse_mps"] = math.sqrt(
                    train_velocity_squared / len(datasets["train"]))
        history.append(row)
        if valid_loss < best_valid - 1e-9:
            best_valid = valid_loss
            best_state = {key: value.detach().clone()
                          for key, value in eval_model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    eval_model.load_state_dict(best_state)
    eval_model.eval()
    test_rmse = None
    if test_loader is not None:
        with torch.inference_mode():
            test_squared = torch.zeros(6, dtype=torch.float64)
            for batch_x, batch_y in test_loader:
                test_pred = target_norm.inverse(eval_model(batch_x))
                test_true = target_norm.inverse(batch_y)
                test_squared += torch.sum((test_pred - test_true).to(torch.float64) ** 2, dim=0)
            test_rmse = (test_squared / len(datasets["test"])).sqrt().tolist()
    training = {
        "dataset_manifest_sha256": _sha256(dataset_path),
        "voyages": [{key: value for key, value in voyage.items()
                     if key not in ("imu", "starts", "targets")}
                    for voyage in voyages],
        "settings": {"epochs_max": epochs, "batch_size": batch_size,
                     "learning_rate": learning_rate, "patience": patience,
                     "seed": seed, "optimizer": "Adam", "loss": "scaled_MSE",
                     "input_normalization": input_normalization,
                     "input_normalization_window_seconds": norm_window_seconds,
                     "record_epoch_rmse": record_epoch_rmse,
                     "gradient_clip_norm": 1.0, "torch_version": torch.__version__,
                     "training_device": str(train_device), "validation_device": "cpu",
                     "python_version": sys.version.split()[0]},
        "history": history, "best_valid_mse_scaled": best_valid,
        "test_rmse_by_component": test_rmse,
        "test_evaluated": evaluate_test and bool(grouped["test"]),
        "test_rmse_units": ["m", "m", "m", "m/s", "m/s", "m/s"],
    }
    save_bundle(output_dir, eval_model, input_norm, target_norm,
                target_definition=dataset_manifest["target_definition"],
                target_sign=dataset_manifest["target_sign"],
                 label_rate_hz=dataset_manifest["label_rate_hz"], training=training,
                 input_names=tuple(dataset_manifest.get("model_input_names", IMU_FEATURES)),
                 input_units=tuple(dataset_manifest.get("model_input_units", IMU_UNITS)),
                 input_frame=dataset_manifest.get("model_input_frame", IMU_FRAME),
                 output_names=tuple(dataset_manifest.get("model_output_names",
                                                         PREDICTION_FIELDS)),
                 output_units=tuple(dataset_manifest.get("model_output_units",
                                                         PREDICTION_UNITS)),
                 output_frame=dataset_manifest.get("model_output_frame", STATE_FRAME),
                 output_sign=dataset_manifest.get("model_output_sign",
                                                  "additive_to_pre_update_state"))
    if update_rows is not None:
        update_log_csv.parent.mkdir(parents=True, exist_ok=True)
        with update_log_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=update_rows[0].keys())
            writer.writeheader()
            writer.writerows(update_rows)
    return {"best_epoch": min(history, key=lambda row: row["valid_mse_scaled"])["epoch"],
            "best_valid_mse_scaled": best_valid, "test_rmse_by_component": test_rmse,
            "model_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "directml"),
                        default="auto")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate held-out Test only after all model selection is frozen")
    args = parser.parse_args()
    result = train(args.dataset, args.output_dir, epochs=args.epochs,
                   batch_size=args.batch_size, learning_rate=args.learning_rate,
                   patience=args.patience, seed=args.seed,
                   evaluate_test=args.evaluate_test, device=args.device)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
