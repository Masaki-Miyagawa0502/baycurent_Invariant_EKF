"""Train the frozen final CNN-LSTM on all development data for 26 epochs."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys

import torch
from torch.utils.data import DataLoader

from i03_interface import IMU_FEATURES, IMU_FRAME, IMU_UNITS
from l07_model import (LABEL_COLUMNS, PREDICTION_FIELDS, PREDICTION_UNITS,
                       STATE_FRAME, CnnLstm6, Standardizer, save_bundle)
from l07_train import VoyageDataset, _prepare, _sha256


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output/l06_final_additional_inputs_20261104/dataset.json"
OUT = (ROOT / "output/l06_final_extended_4s_frd_cnn64_128_variational20_"
       "lr1e4_seed7_20261104")
DATASET = OUT / "dataset.json"
MODEL = OUT / "model"

EPOCHS = 26
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
SEED = 7


def prepare_dataset() -> None:
    """Move T8 into Train and record the frozen external evaluation split."""
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    config = source["model_config"]
    expected = (200, 4, 64, 128, 100, 1, False, 0.01,
                "variational", 0.20, 4, 2, "valid")
    actual = (config["sample_rate_hz"], config["window_seconds"],
              config["conv1_channels"], config["conv2_channels"],
              config["hidden_size"], config["lstm_layers"],
              config["bidirectional"], config["dropout_probability"],
              config["dropout_mode"],
              config["lstm_variational_dropout_probability"],
              config["pool1_stride"], config["pool2_stride"],
              config["cnn_padding_mode"])
    if actual != expected:
        raise ValueError(f"source model settings differ: {actual}")

    valid_ids = [v["id"] for v in source["voyages"] if v["split"] == "valid"]
    if valid_ids != ["T8_s000"]:
        raise ValueError(f"expected only T8_s000 in Valid, got {valid_ids}")
    for voyage in source["voyages"]:
        voyage["split"] = "train"
    source["final_training"] = {
        "development_validation_added_to_train": ["T8_s000"],
        "additional_train_runs": ["T5", "T7", "test1", "T1_1103",
                                  "T3_1103", "T5_1103"],
        "fixed_epochs": EPOCHS,
        "epoch_source": "T8 development validation; frozen before final evaluation",
        "final_evaluation_runs": [],
        "analysis_only_runs": [],
        "hyperparameters_frozen": True,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(source, indent=2, ensure_ascii=False) + "\n"
    if DATASET.exists():
        if DATASET.read_text(encoding="utf-8") != serialized:
            if (MODEL / "manifest.json").exists():
                raise ValueError("trained model exists for a different final dataset")
            DATASET.write_text(serialized, encoding="utf-8")
    else:
        DATASET.write_text(serialized, encoding="utf-8")


def train_final(dataset_path: Path = DATASET, model_dir: Path = MODEL,
                output_dir: Path = OUT, *, epochs: int = EPOCHS,
                batch_size: int = BATCH_SIZE, learning_rate: float = LEARNING_RATE,
                 seed: int = SEED, gradient_clip_norm: float = 1.0) -> dict:
    """Fit all scalers on final Train and save the selected final-epoch weights."""
    if ((output_dir / "DO_NOT_USE_5HZ_FINAL_MODEL.json").exists() or
            (output_dir / "DO_NOT_USE_OLD_FINAL_MODEL.json").exists()):
        raise RuntimeError(
            "This final-training output was retired on 2026-11-05")
    if (epochs <= 0 or batch_size <= 0 or not math.isfinite(learning_rate)
            or learning_rate <= 0 or not math.isfinite(gradient_clip_norm)
            or gradient_clip_norm <= 0):
        raise ValueError("Training parameters must be positive and finite")
    if (model_dir / "manifest.json").exists():
        raise FileExistsError("final model already exists; refusing to overwrite")

    torch.manual_seed(seed)
    random.seed(seed)
    config, dataset_manifest, voyages = _prepare(dataset_path, require_valid=False)
    train_voyages = [v for v in voyages if v["split"] == "train"]
    if len(train_voyages) != len(voyages):
        raise ValueError("final dataset must contain Train voyages only")

    norm_window_seconds = dataset_manifest.get(
        "input_normalization_window_seconds", config.window_seconds)
    norm_window_samples = round(norm_window_seconds * config.sample_rate_hz)
    selected_imu = []
    for voyage in train_voyages:
        used = torch.zeros(len(voyage["imu"]), dtype=torch.bool)
        for first in voyage["starts"]:
            last = first + config.window_samples - 1
            norm_first = last - norm_window_samples + 1
            if norm_first < 0:
                raise ValueError(f"{voyage['id']}: insufficient normalization history")
            used[norm_first:last + 1] = True
        selected_imu.append(voyage["imu"][used])
    input_norm = Standardizer.fit(torch.cat(selected_imu))
    target_norm = Standardizer.fit(torch.cat([v["targets"] for v in train_voyages]))
    dataset = VoyageDataset(train_voyages, config, input_norm, target_norm)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=generator)

    device = torch.device("cpu")
    model = CnnLstm6(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(batch_x) - batch_y) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_x)
        epoch_loss = total_loss / len(dataset)
        history.append({"epoch": epoch, "train_mse_scaled": epoch_loss})
        print(f"epoch={epoch:02d}/{epochs} train_mse_scaled={epoch_loss:.9f}",
              flush=True)

    model.eval()
    training = {
        "dataset_manifest_sha256": _sha256(dataset_path),
        "voyages": [{key: value for key, value in voyage.items()
                     if key not in ("imu", "starts", "targets")}
                    for voyage in voyages],
        "settings": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "optimizer": "Adam",
            "loss": "scaled_MSE",
            "input_normalization": "selected_train_windows_only",
            "input_normalization_window_seconds": norm_window_seconds,
            "gradient_clip_norm": gradient_clip_norm,
            "training_device": "cpu",
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "weight_selection": "fixed final epoch",
            "development_best_epoch": epochs,
            "validation_used_during_final_training": False,
        },
        "history": history,
        "final_epoch": epochs,
        "train_samples": len(dataset),
        "test_evaluated": False,
        "test_rmse_by_component": None,
        "test_rmse_units": ["m", "m", "m", "m/s", "m/s", "m/s"],
    }
    save_bundle(
        model_dir, model, input_norm, target_norm,
        target_definition=dataset_manifest["target_definition"],
        target_sign=dataset_manifest["target_sign"],
        label_rate_hz=dataset_manifest["label_rate_hz"],
        training=training,
        input_names=tuple(dataset_manifest.get("model_input_names", IMU_FEATURES)),
        input_units=tuple(dataset_manifest.get("model_input_units", IMU_UNITS)),
        input_frame=dataset_manifest.get("model_input_frame", IMU_FRAME),
        output_names=tuple(dataset_manifest.get("model_output_names", PREDICTION_FIELDS)),
        output_units=tuple(dataset_manifest.get("model_output_units", PREDICTION_UNITS)),
        output_frame=dataset_manifest.get("model_output_frame", STATE_FRAME),
        output_sign=dataset_manifest.get("model_output_sign",
                                        "additive_to_pre_update_state"),
    )
    result = {
        "model_dir": str(model_dir),
        "epochs": epochs,
        "train_samples": len(dataset),
        "final_train_mse_scaled": history[-1]["train_mse_scaled"],
    }
    (output_dir / "final_training_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    prepare_dataset()
    result = train_final()
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
