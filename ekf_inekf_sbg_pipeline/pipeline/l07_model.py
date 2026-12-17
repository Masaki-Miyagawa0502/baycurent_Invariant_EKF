"""L07 causal CNN + LSTM regression model and its frozen inference bundle.

The CNN convolution geometry, pooling region sizes, and 100 LSTM units follow
Liu et al. (2024). Pooling strides are configurable trial parameters.
Filter counts, tensor connection, one-way single layer, and six outputs are L07
implementation choices; they are not claimed to be specified by the paper.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from i03_interface import (IMU_FEATURES, IMU_FRAME, IMU_UNITS, PREDICTION_FIELDS,
                           PREDICTION_UNITS, STATE_FRAME)


SCHEMA = "l07-cnn-lstm-v1"
TARGET_SIGN = "reference_minus_pre_update_state"
LABEL_COLUMNS = ("stamp", "dp_e", "dp_n", "dp_u", "dv_e", "dv_n", "dv_u")
NAV_IMU_FEATURES = ("omega_n", "omega_e", "omega_u", "acc_n", "acc_e", "acc_u")
NAV_IMU_UNITS = ("rad/s", "rad/s", "rad/s", "m/s^2", "m/s^2", "m/s^2")
NAV_IMU_FRAME = "NEU"
BODY_CORRECTION_FIELDS = ("position_error_f_m", "position_error_r_m",
                          "position_error_d_m", "velocity_error_f_mps",
                          "velocity_error_r_mps", "velocity_error_d_mps")
BODY_CORRECTION_UNITS = ("m", "m", "m", "m/s", "m/s", "m/s")
BODY_CORRECTION_FRAME = "SBG_FRD"
BODY_OUTPUT_SIGN = "rotate_to_ENU_then_additive_to_pre_update_state"


@dataclass(frozen=True)
class L07Config:
    sample_rate_hz: float = 100.0
    window_seconds: float = 6.0
    conv1_channels: int = 16  # Paper does not specify filter counts.
    conv2_channels: int = 32
    hidden_size: int = 100
    lstm_layers: int = 1
    bidirectional: bool = False
    dropout_probability: float = 0.01
    dropout_mode: str = "standard"
    lstm_variational_dropout_probability: float = 0.10
    pool1_stride: int = 4
    pool2_stride: int = 2
    cnn_padding_mode: str = "auto"
    max_imu_age_s: float | None = None
    sample_period_tolerance: float = 0.20

    def __post_init__(self) -> None:
        for name in ("sample_rate_hz", "window_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_imu_age_s is not None and (
                not math.isfinite(self.max_imu_age_s) or self.max_imu_age_s <= 0):
            raise ValueError("max_imu_age_s must be finite and positive")
        samples = self.sample_rate_hz * self.window_seconds
        if abs(samples - round(samples)) > 1e-8:
            raise ValueError("window_seconds * sample_rate_hz must be integral")
        if min(self.conv1_channels, self.conv2_channels, self.hidden_size,
               self.lstm_layers) < 1:
            raise ValueError("CNN channels and LSTM units must be positive")
        if min(self.conv1_kernel, self.conv1_stride) < 1:
            raise ValueError("sample_rate_hz is too low for Conv1 geometry")
        if any(not isinstance(getattr(self, name), int) or getattr(self, name) < 1
               for name in ("pool1_stride", "pool2_stride")):
            raise ValueError("pooling strides must be positive integers")
        if not (0 <= self.dropout_probability < 1):
            raise ValueError("dropout_probability must be in [0, 1)")
        if not (0 <= self.lstm_variational_dropout_probability < 1):
            raise ValueError("lstm_variational_dropout_probability must be in [0, 1)")
        if self.dropout_mode not in ("standard", "variational"):
            raise ValueError("dropout_mode must be standard or variational")
        if self.cnn_padding_mode not in (
                "auto", "valid", "causal_same", "right_same", "symmetric_same"):
            raise ValueError(
                "cnn_padding_mode must be auto, valid, causal_same, "
                "right_same, or symmetric_same")
        if not (0 <= self.sample_period_tolerance < 1):
            raise ValueError("sample_period_tolerance must be in [0, 1)")
        if self.cnn_time_steps < 1:
            raise ValueError("window leaves no LSTM time step")

    @property
    def window_samples(self) -> int:
        return round(self.sample_rate_hz * self.window_seconds)

    @property
    def allowed_imu_age_s(self) -> float:
        return 1 / self.sample_rate_hz if self.max_imu_age_s is None else self.max_imu_age_s

    @property
    def cnn_time_steps(self) -> int:
        return self._time_steps(self.resolved_padding_mode)

    @property
    def conv1_kernel(self) -> int:
        return round(16 * self.sample_rate_hz / 100)

    @property
    def conv1_stride(self) -> int:
        return round(6 * self.sample_rate_hz / 100)

    @property
    def receptive_field_samples(self) -> int:
        return self.conv1_kernel + (3 + 5 * self.pool1_stride) * self.conv1_stride

    @property
    def output_stride_samples(self) -> int:
        return 2 * self.pool1_stride * self.pool2_stride * self.conv1_stride

    @property
    def resolved_padding_mode(self) -> str:
        if self.cnn_padding_mode == "auto":
            return "valid" if self._time_steps("valid") >= 2 else "causal_same"
        return self.cnn_padding_mode

    def _time_steps(self, padding_mode: str) -> int:
        n = self.window_samples
        for index, (kernel, stride) in enumerate(((self.conv1_kernel, self.conv1_stride),
                                                   (4, self.pool1_stride),
                                                   (4, 2),
                                                   (2, self.pool2_stride))):
            if index in (0, 2) and padding_mode in (
                    "causal_same", "right_same", "symmetric_same"):
                n = math.ceil(n / stride)
            else:
                n = (n - kernel) // stride + 1
        return n


class CausalSameTimePad(nn.Module):
    """Left-pad the time axis so strided convolution keeps ceil(T/stride)."""

    def __init__(self, kernel: int, stride: int):
        super().__init__()
        self.kernel = kernel
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time_steps = x.shape[2]
        pad = (math.ceil(time_steps / self.stride) - 1) * self.stride + self.kernel - time_steps
        return F.pad(x, (0, 0, pad, 0))


class SameTimePad(nn.Module):
    """Pad the time axis to ceil(T/stride) with selectable alignment."""

    def __init__(self, kernel: int, stride: int, alignment: str):
        super().__init__()
        if alignment not in ("right", "symmetric"):
            raise ValueError("alignment must be right or symmetric")
        self.kernel = kernel
        self.stride = stride
        self.alignment = alignment

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time_steps = x.shape[2]
        total = ((math.ceil(time_steps / self.stride) - 1) * self.stride +
                 self.kernel - time_steps)
        if self.alignment == "right":
            left, right = 0, total
        else:
            left, right = total // 2, total - total // 2
        return F.pad(x, (0, 0, left, right))


class LockedDropout(nn.Module):
    """Use one feature mask for every time step in each sequence."""

    def __init__(self, probability: float):
        super().__init__()
        self.probability = probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0:
            return x
        mask = F.dropout(x.new_ones((x.shape[0], 1, x.shape[2])),
                         p=self.probability, training=True)
        return x * mask


class VariationalLSTM(nn.Module):
    """LSTM with a fixed recurrent hidden-state mask per sequence and layer."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 bidirectional: bool, dropout_probability: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.dropout_probability = dropout_probability
        directions = 2 if bidirectional else 1
        self.layers = nn.ModuleList([
            nn.ModuleList([
                nn.LSTMCell(input_size if layer == 0 else hidden_size * directions,
                            hidden_size)
                for _ in range(directions)
            ]) for layer in range(num_layers)
        ])
        self.input_dropout = LockedDropout(dropout_probability)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        final_h, final_c = [], []
        for cells in self.layers:
            x = self.input_dropout(x)
            direction_outputs = []
            for direction, cell in enumerate(cells):
                h = x.new_zeros((x.shape[0], self.hidden_size))
                c = x.new_zeros((x.shape[0], self.hidden_size))
                if self.training and self.dropout_probability:
                    recurrent_mask = F.dropout(h.new_ones(h.shape),
                                               p=self.dropout_probability, training=True)
                else:
                    recurrent_mask = None
                outputs = [None] * x.shape[1]
                indices = (range(x.shape[1]) if direction == 0
                           else range(x.shape[1] - 1, -1, -1))
                for index in indices:
                    recurrent_h = h if recurrent_mask is None else h * recurrent_mask
                    if x.device.type == "privateuseone":
                        # DirectML has no fused LSTMCell kernel. Keep the same
                        # parameters and gate order using supported primitives.
                        gates = (F.linear(x[:, index], cell.weight_ih, cell.bias_ih)
                                 + F.linear(recurrent_h, cell.weight_hh, cell.bias_hh))
                        input_gate, forget_gate, candidate, output_gate = gates.chunk(4, dim=1)
                        c = (forget_gate.sigmoid() * c
                             + input_gate.sigmoid() * candidate.tanh())
                        h = output_gate.sigmoid() * c.tanh()
                    else:
                        h, c = cell(x[:, index], (recurrent_h, c))
                    outputs[index] = h
                direction_outputs.append(torch.stack(outputs, dim=1))
                final_h.append(h)
                final_c.append(c)
            x = torch.cat(direction_outputs, dim=2) if self.bidirectional else direction_outputs[0]
        return x, (torch.stack(final_h), torch.stack(final_c))


class CnnLstm6(nn.Module):
    """[batch, time, six IMU axes] -> [batch, six ENU corrections]."""

    def __init__(self, config: L07Config):
        super().__init__()
        self.config = config
        mode = config.resolved_padding_mode

        def padding(kernel: int, stride: int) -> list[nn.Module]:
            if mode == "causal_same":
                return [CausalSameTimePad(kernel, stride)]
            if mode == "right_same":
                return [SameTimePad(kernel, stride, "right")]
            if mode == "symmetric_same":
                return [SameTimePad(kernel, stride, "symmetric")]
            return []

        padding1 = padding(config.conv1_kernel, config.conv1_stride)
        padding2 = padding(4, 2)
        self.cnn = nn.Sequential(
            *padding1,
            nn.Conv2d(1, config.conv1_channels, (config.conv1_kernel, 1),
                      stride=(config.conv1_stride, 1)),
            nn.ReLU(),
            nn.MaxPool2d((4, 1), stride=(config.pool1_stride, 1)),
            *padding2,
            nn.Conv2d(config.conv1_channels, config.conv2_channels,
                      (4, 1), stride=(2, 1)),
            nn.ReLU(),
            nn.MaxPool2d((2, 1), stride=(config.pool2_stride, 1)),
        )
        # Flatten only channel and axis dimensions. Full time Flatten would leave
        # a single step and remove the sequence that the LSTM must process.
        self.cnn_dropout = nn.Dropout(config.dropout_probability)
        if config.dropout_mode == "variational":
            self.lstm = VariationalLSTM(config.conv2_channels * 6, config.hidden_size,
                                        config.lstm_layers, config.bidirectional,
                                        config.lstm_variational_dropout_probability)
        else:
            self.lstm = nn.LSTM(config.conv2_channels * 6, config.hidden_size,
                                num_layers=config.lstm_layers, batch_first=True,
                                bidirectional=config.bidirectional)
        self.head = nn.Linear(config.hidden_size * (2 if config.bidirectional else 1), 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.config.window_samples, 6):
            raise ValueError(f"expected [batch,{self.config.window_samples},6]")
        z = self.cnn(x.unsqueeze(1))  # [B, C, reduced_time, six axes]
        z = z.permute(0, 2, 1, 3).flatten(start_dim=2)
        z = self.cnn_dropout(z)
        _, (h_n, _) = self.lstm(z)  # zero state for every independent window
        last = (torch.cat((h_n[-2], h_n[-1]), dim=1)
                if self.config.bidirectional else h_n[-1])
        return self.head(last)


@dataclass(frozen=True)
class Standardizer:
    mean: tuple[float, ...]
    scale: tuple[float, ...]

    @classmethod
    def fit(cls, data: torch.Tensor) -> "Standardizer":
        if data.ndim != 2 or data.shape[1] != 6 or data.shape[0] < 1:
            raise ValueError("normalization data must be [observations,6]")
        values = data.to(torch.float64)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("normalization data contains non-finite values")
        mean = values.mean(dim=0)
        scale = values.std(dim=0, unbiased=False).clamp_min(1e-8)
        return cls(tuple(mean.tolist()), tuple(scale.tolist()))

    def validate(self) -> None:
        if len(self.mean) != 6 or len(self.scale) != 6:
            raise ValueError("normalization must have six means and scales")
        if any(not math.isfinite(x) for x in (*self.mean, *self.scale)):
            raise ValueError("normalization contains non-finite values")
        if any(x <= 0 for x in self.scale):
            raise ValueError("normalization scales must be positive")

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        self.validate()
        return (values - values.new_tensor(self.mean)) / values.new_tensor(self.scale)

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        self.validate()
        return values * values.new_tensor(self.scale) + values.new_tensor(self.mean)


def causal_window(stamps: list[float], values: torch.Tensor, end_s: float,
                  config: L07Config) -> torch.Tensor:
    """Select only observed past samples; reject gaps and stale endpoints.

    Input is already at config.sample_rate_hz. No implicit resampling is allowed.
    """
    if len(stamps) != len(values) or values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("IMU time/value dimensions differ")
    if not math.isfinite(end_s) or not stamps or any(not math.isfinite(s) for s in stamps):
        raise ValueError("IMU times must be finite and nonempty")
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("IMU times must strictly increase")
    last = bisect_right(stamps, end_s) - 1
    first = last - config.window_samples + 1
    if first < 0 or end_s - stamps[last] > config.allowed_imu_age_s + 1e-9:
        raise ValueError("insufficient or stale causal IMU history")
    period = 1.0 / config.sample_rate_hz
    chosen = stamps[first:last + 1]
    if any(abs(b - a - period) > config.sample_period_tolerance * period + 1e-8
           for a, b in zip(chosen, chosen[1:])):
        raise ValueError("IMU history has a gap or unexpected sample rate")
    window = values[first:last + 1]
    if not bool(torch.isfinite(window).all()):
        raise ValueError("IMU history contains non-finite values")
    return window


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def architecture_name(config: L07Config) -> str:
    suffix = "-variational-dropout" if config.dropout_mode == "variational" else ""
    if config.lstm_layers == 1 and not config.bidirectional:
        return "cnn-lstm-one-way-one-layer" + suffix
    return (f"cnn-lstm-{'bidirectional' if config.bidirectional else 'one-way'}-"
            f"{config.lstm_layers}-layer{suffix}")


def save_bundle(directory: Path, model: CnnLstm6, input_norm: Standardizer,
                target_norm: Standardizer, *, target_definition: str,
                target_sign: str, label_rate_hz: float, training: dict,
                input_names: tuple[str, ...] = IMU_FEATURES,
                input_units: tuple[str, ...] = IMU_UNITS,
                input_frame: str = IMU_FRAME,
                output_names: tuple[str, ...] = PREDICTION_FIELDS,
                output_units: tuple[str, ...] = PREDICTION_UNITS,
                output_frame: str = STATE_FRAME,
                output_sign: str = "additive_to_pre_update_state") -> None:
    """Write weights and a checked manifest; caller must supply target meaning."""
    if not target_definition.strip() or not math.isfinite(label_rate_hz) or label_rate_hz <= 0:
        raise ValueError("target_definition and label_rate_hz are required")
    if target_sign != TARGET_SIGN:
        raise ValueError(f"target_sign must be {TARGET_SIGN}")
    input_norm.validate()
    target_norm.validate()
    profiles = {
        (tuple(IMU_FEATURES), tuple(IMU_UNITS), IMU_FRAME),
        (NAV_IMU_FEATURES, NAV_IMU_UNITS, NAV_IMU_FRAME),
    }
    if (tuple(input_names), tuple(input_units), input_frame) not in profiles:
        raise ValueError("unsupported L07 model input interface")
    output_profiles = {
        (tuple(PREDICTION_FIELDS), tuple(PREDICTION_UNITS), STATE_FRAME,
         "additive_to_pre_update_state"),
        (BODY_CORRECTION_FIELDS, BODY_CORRECTION_UNITS, BODY_CORRECTION_FRAME,
         BODY_OUTPUT_SIGN),
    }
    if (tuple(output_names), tuple(output_units), output_frame, output_sign) not in output_profiles:
        raise ValueError("unsupported L07 model output interface")
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "weights.pt"
    torch.save(model.cpu().state_dict(), weights)
    manifest = {
        "schema": SCHEMA, "architecture": architecture_name(model.config),
        "config": asdict(model.config), "weights_sha256": _sha256(weights),
        "input_names": list(input_names), "input_units": list(input_units),
        "input_frame": input_frame, "output_names": list(output_names),
        "output_units": list(output_units), "output_frame": output_frame,
        "output_sign": output_sign,
        "target_definition": target_definition, "target_sign": target_sign,
        "label_rate_hz": label_rate_hz,
        "input_normalization": asdict(input_norm),
        "target_normalization": asdict(target_norm), "training": training,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_bundle(directory: Path) -> tuple[CnnLstm6, Standardizer, Standardizer, dict]:
    retirement_markers = (
        directory / "DO_NOT_USE_5HZ_FINAL_MODEL.json",
        directory.parent / "DO_NOT_USE_5HZ_FINAL_MODEL.json",
        directory / "DO_NOT_USE_OLD_FINAL_MODEL.json",
        directory.parent / "DO_NOT_USE_OLD_FINAL_MODEL.json",
    )
    if any(marker.exists() for marker in retirement_markers):
        raise RuntimeError(
            f"Refusing to load retired 5 Hz LPF final model: {directory}")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        "schema": SCHEMA,
        "target_sign": TARGET_SIGN,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("L07 model interface/architecture mismatch")
    profiles = {
        (tuple(IMU_FEATURES), tuple(IMU_UNITS), IMU_FRAME),
        (NAV_IMU_FEATURES, NAV_IMU_UNITS, NAV_IMU_FRAME),
    }
    input_profile = (tuple(manifest.get("input_names", ())),
                     tuple(manifest.get("input_units", ())),
                     manifest.get("input_frame"))
    if input_profile not in profiles:
        raise ValueError("L07 model input interface mismatch")
    output_profiles = {
        (tuple(PREDICTION_FIELDS), tuple(PREDICTION_UNITS), STATE_FRAME,
         "additive_to_pre_update_state"),
        (BODY_CORRECTION_FIELDS, BODY_CORRECTION_UNITS, BODY_CORRECTION_FRAME,
         BODY_OUTPUT_SIGN),
    }
    output_profile = (tuple(manifest.get("output_names", ())),
                      tuple(manifest.get("output_units", ())),
                      manifest.get("output_frame"), manifest.get("output_sign"))
    if output_profile not in output_profiles:
        raise ValueError("L07 model output interface mismatch")
    if not str(manifest.get("target_definition", "")).strip():
        raise ValueError("L07 model target definition is missing")
    weights = directory / "weights.pt"
    if _sha256(weights) != manifest.get("weights_sha256"):
        raise ValueError("L07 model weights checksum mismatch")
    config = L07Config(**manifest["config"])
    if manifest.get("architecture") != architecture_name(config):
        raise ValueError("L07 model architecture mismatch")
    input_norm = Standardizer(**manifest["input_normalization"])
    target_norm = Standardizer(**manifest["target_normalization"])
    input_norm.validate()
    target_norm.validate()
    model = CnnLstm6(config)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    return model, input_norm, target_norm, manifest


def predict(window: torch.Tensor, bundle: tuple[CnnLstm6, Standardizer,
                                                 Standardizer, dict]) -> tuple[float, ...]:
    model, input_norm, target_norm, _ = bundle
    if window.shape != (model.config.window_samples, 6) or not bool(torch.isfinite(window).all()):
        raise ValueError("invalid six-axis inference window")
    with torch.inference_mode():
        normalized = input_norm.transform(window.to(torch.float32)).unsqueeze(0)
        result = target_norm.inverse(model(normalized))[0]
    if not bool(torch.isfinite(result).all()):
        raise ValueError("model produced non-finite prediction")
    return tuple(float(value) for value in result.tolist())


def body_correction_to_enu(correction: tuple[float, ...],
                           quaternion_xyzw: tuple[float, ...]) -> tuple[float, ...]:
    """Rotate proposal 2 FRD position/velocity corrections into ENU."""
    if len(correction) != 6 or len(quaternion_xyzw) != 4 or any(
            not math.isfinite(value) for value in (*correction, *quaternion_xyzw)):
        raise ValueError("finite six-value correction and xyzw quaternion required")
    qx, qy, qz, qw = quaternion_xyzw
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        raise ValueError("attitude quaternion has zero norm")
    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    result = []
    for offset in (0, 3):
        # The InEKF quaternion rotates FLU to ENU; SBG body corrections are FRD.
        vx, vy, vz = correction[offset], -correction[offset + 1], -correction[offset + 2]
        tx = 2 * (qy * vz - qz * vy)
        ty = 2 * (qz * vx - qx * vz)
        tz = 2 * (qx * vy - qy * vx)
        result.extend((vx + qw * tx + qy * tz - qz * ty,
                       vy + qw * ty + qz * tx - qx * tz,
                       vz + qw * tz + qx * ty - qy * tx))
    return tuple(result)


def predict_at(stamps: list[float], values: torch.Tensor, end_s: float,
               bundle: tuple[CnnLstm6, Standardizer, Standardizer, dict]
               ) -> tuple[float, tuple[float, ...]]:
    """Run a frozen model using only the validated IMU history at ``end_s``."""
    model = bundle[0]
    return end_s, predict(causal_window(stamps, values, end_s, model.config), bundle)
