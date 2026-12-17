#!/usr/bin/env python3
"""I03 typed boundaries between IMU/denoiser, DRIFT, and a frozen LSTM."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil


IMU_COLUMNS = ("seq", "stamp", "wx", "wy", "wz", "ax", "ay", "az")
IMU_FEATURES = ("wx", "wy", "wz", "ax", "ay", "az")
IMU_UNITS = ("rad/s", "rad/s", "rad/s", "m/s^2", "m/s^2", "m/s^2")
IMU_FRAME = "SBG_FRD"
STATE_COLUMNS = ("index", "stamp", "x", "y", "z", "vx", "vy", "vz",
                 "qw", "qx", "qy", "qz", "propagated", "corrected")
STATE_FRAME = "ENU"
PREDICTION_FIELDS = ("position_error_e_m", "position_error_n_m", "position_error_u_m",
                     "velocity_error_e_mps", "velocity_error_n_mps", "velocity_error_u_mps")
PREDICTION_UNITS = ("m", "m", "m", "m/s", "m/s", "m/s")
PREDICTION_SIGN = "reference_minus_drift"
MODEL_SCHEMA = "i03-frozen-model-v1"
STATE_OUTPUT_RATE_HZ = 30.0


class ContractError(ValueError):
    """The producer and consumer disagree on an interface property."""


def _finite(value: object, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


def _exact(actual: object, expected: tuple[str, ...], name: str) -> None:
    if actual is None or list(actual) != list(expected):
        raise ContractError(f"{name}: expected {list(expected)}, got {actual}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ImuSample:
    stamp_s: float
    values: tuple[float, ...]
    feature_names: tuple[str, ...] = IMU_FEATURES
    units: tuple[str, ...] = IMU_UNITS
    frame: str = IMU_FRAME

    def validate(self) -> None:
        _finite(self.stamp_s, "IMU stamp_s")
        _exact(self.feature_names, IMU_FEATURES, "IMU features")
        _exact(self.units, IMU_UNITS, "IMU units")
        if self.frame != IMU_FRAME:
            raise ContractError(f"IMU frame must be {IMU_FRAME}")
        if len(self.values) != 6:
            raise ContractError("IMU requires six features")
        for index, value in enumerate(self.values):
            _finite(value, self.feature_names[index])


def validate_denoiser_output(source: ImuSample, output: ImuSample,
                             max_latency_s: float = 0.0) -> None:
    """A denoiser may change values, never the dimensions, units, or frame."""
    source.validate()
    output.validate()
    if not (0 <= output.stamp_s - source.stamp_s <= max_latency_s + 1e-9):
        raise ContractError("Denoiser timestamp/latency differs from contract")


def bypass_denoiser(sample: ImuSample) -> ImuSample:
    sample.validate()
    return sample


@dataclass(frozen=True)
class ModelSpec:
    version: str
    weights_sha256: str
    window_seconds: float
    sample_rate_hz: float
    max_imu_age_s: float
    prediction_rate_hz: float = STATE_OUTPUT_RATE_HZ
    feature_names: tuple[str, ...] = IMU_FEATURES
    feature_units: tuple[str, ...] = IMU_UNITS
    feature_frame: str = IMU_FRAME
    output_names: tuple[str, ...] = PREDICTION_FIELDS
    output_units: tuple[str, ...] = PREDICTION_UNITS
    output_frame: str = STATE_FRAME
    output_sign: str = PREDICTION_SIGN
    resampling: str = "previous_sample_hold"

    def validate(self) -> None:
        if not self.version.strip():
            raise ContractError("Frozen model version is required")
        if not re.fullmatch(r"[0-9a-f]{64}", self.weights_sha256):
            raise ContractError("Frozen model SHA-256 is required")
        _exact(self.feature_names, IMU_FEATURES, "model input dimensions")
        _exact(self.feature_units, IMU_UNITS, "model input units")
        _exact(self.output_names, PREDICTION_FIELDS, "model output dimensions")
        _exact(self.output_units, PREDICTION_UNITS, "model output units")
        if self.feature_frame != IMU_FRAME or self.output_frame != STATE_FRAME:
            raise ContractError("Model input/output coordinate frame mismatch")
        if self.output_sign != PREDICTION_SIGN:
            raise ContractError("Model correction sign mismatch")
        if self.resampling != "previous_sample_hold":
            raise ContractError("Model resampling method mismatch")
        for name in ("window_seconds", "sample_rate_hz", "max_imu_age_s",
                     "prediction_rate_hz"):
            if _finite(getattr(self, name), name) <= 0:
                raise ContractError(f"{name} must be positive")
        if self.prediction_rate_hz != STATE_OUTPUT_RATE_HZ:
            raise ContractError("Model prediction rate must match 30 Hz DRIFT output")
        samples = self.window_seconds * self.sample_rate_hz
        if abs(samples - round(samples)) > 1e-8:
            raise ContractError("window_seconds * sample_rate_hz must be integral")
        if round(samples) < 1:
            raise ContractError("Model window must contain at least one sample")


def load_model_spec(path: Path, weights_path: Path) -> ModelSpec:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != MODEL_SCHEMA:
        raise ContractError(f"Model schema must be {MODEL_SCHEMA}")
    try:
        spec = ModelSpec(
            version=data["model_version"], weights_sha256=data["weights_sha256"],
            window_seconds=data["window_seconds"], sample_rate_hz=data["sample_rate_hz"],
            max_imu_age_s=data["max_imu_age_s"],
            prediction_rate_hz=data["prediction_rate_hz"],
            feature_names=tuple(data["feature_names"]),
            feature_units=tuple(data["feature_units"]),
            feature_frame=data["feature_frame"],
            output_names=tuple(data["output_names"]),
            output_units=tuple(data["output_units"]),
            output_frame=data["output_frame"], output_sign=data["output_sign"],
            resampling=data["resampling"])
    except (KeyError, TypeError) as exc:
        raise ContractError(f"Incomplete model manifest: {exc}") from exc
    spec.validate()
    if sha256(weights_path) != spec.weights_sha256:
        raise ContractError("Frozen model weights SHA-256 mismatch")
    return spec


@dataclass(frozen=True)
class Prediction:
    stamp_s: float
    values: tuple[float, ...]
    model_version: str
    names: tuple[str, ...] = PREDICTION_FIELDS
    units: tuple[str, ...] = PREDICTION_UNITS
    frame: str = STATE_FRAME
    sign: str = PREDICTION_SIGN

    def validate(self, spec: ModelSpec, state_stamp_s: float) -> None:
        spec.validate()
        if abs(_finite(self.stamp_s, "prediction stamp") -
               _finite(state_stamp_s, "DRIFT state stamp")) > 1e-6:
            raise ContractError("Prediction timestamp differs from DRIFT state")
        if self.model_version != spec.version:
            raise ContractError("Prediction model version mismatch")
        _exact(self.names, PREDICTION_FIELDS, "prediction dimensions")
        _exact(self.units, PREDICTION_UNITS, "prediction units")
        if self.frame != STATE_FRAME or self.sign != PREDICTION_SIGN:
            raise ContractError("Prediction frame/sign mismatch")
        if len(self.values) != 6:
            raise ContractError("Prediction must contain position and velocity xyz only")
        for index, value in enumerate(self.values):
            _finite(value, self.names[index])


def build_causal_window(history: list[ImuSample], end_s: float,
                        spec: ModelSpec) -> tuple[ImuSample, ...]:
    """Fixed-size [N, 6] window ending at end_s; N=window_seconds*sample_rate_hz."""
    spec.validate()
    _finite(end_s, "window end_s")
    stamps = [sample.stamp_s for sample in history]
    if not stamps or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ContractError("IMU history must have strictly increasing timestamps")
    count = round(spec.window_seconds * spec.sample_rate_hz)
    first_grid = end_s - (count - 1) / spec.sample_rate_hz
    output = []
    for index in range(count):
        grid_stamp = first_grid + index / spec.sample_rate_hz
        source_index = bisect_right(stamps, grid_stamp + 1e-10) - 1
        if source_index < 0:
            raise ContractError("IMU window lacks past samples")
        source = history[source_index]
        source.validate()
        if grid_stamp - source.stamp_s > spec.max_imu_age_s + 1e-9:
            raise ContractError("IMU window contains stale data")
        output.append(ImuSample(grid_stamp, source.values))
    return tuple(output)


@dataclass(frozen=True)
class InferenceRequest:
    """The only data allowed across the frozen-model input boundary."""

    state_stamp_s: float
    model_version: str
    window: tuple[ImuSample, ...]

    def to_payload(self, spec: ModelSpec) -> dict:
        spec.validate()
        stamp = _finite(self.state_stamp_s, "DRIFT state stamp")
        if self.model_version != spec.version:
            raise ContractError("Request model version mismatch")
        expected_count = round(spec.window_seconds * spec.sample_rate_hz)
        if len(self.window) != expected_count:
            raise ContractError("Request window dimensions mismatch")
        for index, sample in enumerate(self.window):
            sample.validate()
            expected_stamp = stamp - (expected_count - 1 - index) / spec.sample_rate_hz
            if abs(sample.stamp_s - expected_stamp) > 1e-6:
                raise ContractError("Request sampling grid mismatch")
        return {
            "model_version": self.model_version,
            "state_stamp_s": stamp,
            "shape": [expected_count, len(IMU_FEATURES)],
            "feature_names": list(IMU_FEATURES),
            "feature_units": list(IMU_UNITS),
            "feature_frame": IMU_FRAME,
            "sample_rate_hz": spec.sample_rate_hz,
            "values": [list(sample.values) for sample in self.window],
        }


def prepare_inference_request(history: list[ImuSample], state_stamp_s: float,
                              spec: ModelSpec) -> InferenceRequest:
    window = build_causal_window(history, state_stamp_s, spec)
    request = InferenceRequest(state_stamp_s, spec.version, window)
    request.to_payload(spec)
    return request


def validate_imu_csv(path: Path) -> dict:
    count, first, previous = 0, None, None
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        _exact(reader.fieldnames, IMU_COLUMNS, "IMU CSV columns")
        for row in reader:
            if None in row:
                raise ContractError("IMU CSV row has extra columns")
            stamp = _finite(row["stamp"], "IMU stamp")
            if previous is not None and stamp <= previous:
                raise ContractError("IMU timestamps must increase")
            if _finite(row["seq"], "IMU seq") != count:
                raise ContractError("IMU seq must be consecutive")
            ImuSample(stamp, tuple(_finite(row[key], key) for key in IMU_FEATURES)).validate()
            first = stamp if first is None else first
            previous, count = stamp, count + 1
    if not count:
        raise ContractError("IMU CSV is empty")
    return {"rows": count, "first_stamp_s": first, "last_stamp_s": previous}


def validate_state_csv(path: Path, output_rate_hz: float = STATE_OUTPUT_RATE_HZ) -> dict:
    count, first, previous = 0, None, None
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        _exact(reader.fieldnames, STATE_COLUMNS, "DRIFT state CSV columns")
        for row in reader:
            if None in row:
                raise ContractError("DRIFT state CSV row has extra columns")
            stamp = _finite(row["stamp"], "state stamp")
            if _finite(row["index"], "state index") != count:
                raise ContractError("State index must be consecutive")
            if previous is not None and abs(stamp - previous - 1 / output_rate_hz) > 1e-5:
                raise ContractError("State output is not 30 Hz")
            for key in STATE_COLUMNS[2:12]:
                _finite(row[key], key)
            for key in ("propagated", "corrected"):
                if row[key] not in ("0", "1"):
                    raise ContractError(f"{key} must be a Boolean 0/1")
            first = stamp if first is None else first
            previous, count = stamp, count + 1
    if not count:
        raise ContractError("DRIFT state CSV is empty")
    return {"rows": count, "first_stamp_s": first, "last_stamp_s": previous,
            "output_rate_hz": output_rate_hz}


def run_bypass(input_dir: Path, drift_state: Path, output_dir: Path) -> dict:
    """Validated file boundary; byte-identical output proves I03 bypass."""
    imu_path = input_dir / "imu_queue_input.csv"
    lstm_path = input_dir / "lstm_imu_input.csv"
    imu = validate_imu_csv(imu_path)
    if sha256(imu_path) != sha256(lstm_path):
        raise ContractError("LSTM candidate input differs from IMU-only source")
    state = validate_state_csv(drift_state)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "inekf_bypass.csv"
    if output.resolve() == drift_state.resolve():
        raise ContractError("Bypass output must differ from DRIFT state source")
    shutil.copyfile(drift_state, output)
    if sha256(output) != sha256(drift_state):
        raise ContractError("Bypass changed DRIFT state bytes")
    manifest = {
        "schema": "i03-interface-run-v1", "mode": "bypass", "denoiser": "identity",
        "model_version": None, "lstm_inference_executed": False,
        "imu": {**imu, "feature_names": IMU_FEATURES, "units": IMU_UNITS,
                "frame": IMU_FRAME, "sha256": sha256(imu_path)},
        "state": {**state, "frame": STATE_FRAME,
                  "sha256": sha256(output), "source_sha256": sha256(drift_state)},
        "future_prediction": {"names": PREDICTION_FIELDS, "units": PREDICTION_UNITS,
                              "frame": STATE_FRAME, "sign": PREDICTION_SIGN,
                              "yaw_output": False},
    }
    (output_dir / "i03_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
