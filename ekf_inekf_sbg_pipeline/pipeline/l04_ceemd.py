#!/usr/bin/env python3
"""Causal six-axis CEEMD/wavelet IMU processor specified by L03."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import time

import numpy as np
import pywt
from PyEMD import EMD
from scipy import sparse
from scipy.sparse.linalg import factorized

from i03_interface import ContractError, ImuSample, validate_denoiser_output


SPEC_ID = "ceemd-wavelet-v2"
V1_SPEC_ID = "ceemd-wavelet-v1"
AXES = ("wx", "wy", "wz", "ax", "ay", "az")
WAVELET = pywt.Wavelet("sym8")
EMD_V1_OPTIONS = {
    "extrema_detection": "simple", "spline_kind": "cubic", "nbsym": 2,
    "FIXE": 0, "FIXE_H": 5, "MAX_ITERATION": 1000,
    "range_thr": 0.001, "total_power_thr": 0.005,
    "energy_ratio_thr": 0.2, "std_thr": 0.2, "svar_thr": 0.001,
    "scale_factor": 1.0,
}


@dataclass(frozen=True)
class CeemdConfig:
    sample_rate_hz: float = 200.0
    window_seconds: float = 6.0
    rate_tolerance: float = 0.20
    noise_pairs: int = 4
    fixe_h: int = 5
    noise_fraction: float = 0.10
    seed_base: int = 103
    max_imf: int = 7
    cosine_threshold: float = 0.75
    wavelet_level_cap: int = 5
    wavelet_threshold_scale: float = 32.0
    roughness_alpha: float = 3.0
    constant_std_floor: float = 1e-12
    emd_options: dict = field(default_factory=lambda: EMD_V1_OPTIONS.copy())

    def __post_init__(self) -> None:
        if not math.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive and finite")
        if (not math.isfinite(self.window_seconds) or self.window_seconds <= 0
                or round(self.window_seconds * self.sample_rate_hz) < 32):
            raise ValueError("window_seconds must be positive and contain at least 32 samples")
        if type(self.noise_pairs) is not int or self.noise_pairs < 1:
            raise ValueError("noise_pairs must be a positive integer")
        if type(self.fixe_h) is not int or self.fixe_h < 1:
            raise ValueError("fixe_h must be a positive integer")
        if (type(self.cosine_threshold) not in (int, float)
                or not math.isfinite(self.cosine_threshold)
                or not 0 <= self.cosine_threshold <= 1):
            raise ValueError("cosine_threshold must be in [0, 1]")
        if self.rate_tolerance != 0.20 or self.noise_fraction != 0.10:
            raise ValueError("changing fixed L03 constants requires a new specification ID")
        if self.seed_base != 103 or self.max_imf != 7:
            raise ValueError("changing fixed L03 constants requires a new specification ID")
        if self.wavelet_level_cap != 5 or self.roughness_alpha != 3.0 or self.constant_std_floor != 1e-12:
            raise ValueError("changing fixed L03 constants requires a new specification ID")
        if self.wavelet_threshold_scale not in (1.0, 32.0):
            raise ValueError("only the archived v1 or approved v2 wavelet threshold scale is supported")
        if self.emd_options != EMD_V1_OPTIONS:
            raise ValueError("changing fixed L03 EMD options requires a new specification ID")

    @property
    def window_samples(self) -> int:
        return round(self.window_seconds * self.sample_rate_hz)

    @property
    def spec_id(self) -> str:
        return V1_SPEC_ID if self.wavelet_threshold_scale == 1.0 else SPEC_ID

    @property
    def sha256(self) -> str:
        settings = asdict(self)
        if self.fixe_h == 5:
            # Keep the adopted configuration hash identical to archived results.
            settings.pop("fixe_h")
        if self.wavelet_threshold_scale == 1.0:
            # Preserve the hash of archived v1 results exactly.
            settings.pop("wavelet_threshold_scale")
        payload = {"spec_id": self.spec_id, **settings}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class AxisResult:
    value: float
    status: str
    imf_count: int = 0
    first_correlated_rank: int | None = None
    reconstruction_error: float | None = None
    error: str | None = None


@dataclass
class ProcessResult:
    output: ImuSample | None
    status: str
    axes: dict[str, AxisResult]
    elapsed_ms: float
    reason: str | None = None


def _roughness_solver(n: int, alpha: float):
    d2 = sparse.diags((np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)),
                      offsets=(0, 1, 2), shape=(n - 2, n), format="csc")
    matrix = sparse.eye(n, format="csc") + alpha * (d2.T @ d2)
    return factorized(matrix)


def _wavelet_garrote(mode: np.ndarray, level: int,
                     threshold_scale: float = 1.0) -> np.ndarray:
    coeffs = pywt.wavedec(mode, WAVELET, mode="symmetric", level=level)
    detail_one = coeffs[-1]
    sigma = float(np.median(np.abs(detail_one - np.median(detail_one))) / 0.67448975)
    threshold = threshold_scale * sigma * (0.3936 + 0.1829 * math.log2(len(mode)))
    if not math.isfinite(threshold):
        raise ArithmeticError("non-finite wavelet threshold")
    details = ([np.asarray(c) for c in coeffs[1:]] if threshold == 0 else
               [pywt.threshold(c, threshold, mode="garrote") for c in coeffs[1:]])
    return np.asarray(pywt.waverec([coeffs[0], *details], WAVELET,
                                   mode="symmetric")[:len(mode)], dtype=np.float64)


def denoise_axis(x: np.ndarray, noise: np.ndarray, config: CeemdConfig,
                 roughness_solver=None, trace: dict | None = None) -> AxisResult:
    """Process one full causal window; noise shape is [noise_pairs, N]."""
    x = np.asarray(x, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if x.shape != (config.window_samples,) or noise.shape != (config.noise_pairs, len(x)):
        raise ValueError("axis window or noise shape differs from L03")
    if not np.isfinite(x).all() or not np.isfinite(noise).all():
        raise ValueError("axis window and noise must be finite")
    std = float(np.std(x, ddof=0))
    if std < config.constant_std_floor:
        return AxisResult(float(x[-1]), "CONSTANT_BYPASS")

    try:
        # The library's emd() return can include a trend. Always fetch IMF and residue separately.
        decompositions: list[np.ndarray] = []
        for k in range(config.noise_pairs):
            epsilon = config.noise_fraction * std * noise[k]
            for sign in (1.0, -1.0):
                emd = EMD(DTYPE=np.float64,
                          **{**config.emd_options, "FIXE_H": config.fixe_h})
                emd.emd(x + sign * epsilon, max_imf=config.max_imf)
                imfs, _residue = emd.get_imfs_and_residue()
                if imfs.ndim != 2 or imfs.shape[1] != len(x) or len(imfs) > config.max_imf:
                    raise ArithmeticError("invalid IMF array from PyEMD")
                decompositions.append(np.asarray(imfs, dtype=np.float64))

        j_count = max(map(len, decompositions), default=0)
        if j_count < 2:
            return AxisResult(float(x[-1]), "UNSAFE_CLASSIFICATION", imf_count=j_count)
        modes = np.zeros((j_count, len(x)), dtype=np.float64)
        for imfs in decompositions:
            modes[:len(imfs)] += imfs
        modes /= 2 * config.noise_pairs
        residue = x - np.sum(modes, axis=0)
        reconstruction_error = float(np.max(np.abs(x - (np.sum(modes, axis=0) + residue))))
        if trace is not None:
            trace.update({"input": x.copy(), "imfs": modes.copy(), "residue": residue.copy()})

        norm_x = float(np.linalg.norm(x))
        first_correlated = None
        for rank, mode in enumerate(modes, 1):
            denom = norm_x * float(np.linalg.norm(mode))
            if denom == 0 or not math.isfinite(denom):
                return AxisResult(float(x[-1]), "UNSAFE_CLASSIFICATION", j_count,
                                  reconstruction_error=reconstruction_error)
            similarity = abs(float(np.dot(x, mode))) / denom
            if similarity >= config.cosine_threshold:
                first_correlated = rank
                break
        if first_correlated is None or first_correlated == 1:
            return AxisResult(float(x[-1]), "UNSAFE_CLASSIFICATION", j_count,
                              first_correlated, reconstruction_error)

        level = min(config.wavelet_level_cap,
                    pywt.dwt_max_level(len(x), WAVELET.dec_len))
        if level < 1:
            raise ArithmeticError("wavelet decomposition level is zero")
        if roughness_solver is None:
            roughness_solver = _roughness_solver(len(x), config.roughness_alpha)
        output = residue.copy()
        if trace is not None:
            trace["first_correlated_rank"] = first_correlated
            trace["processed_imfs"] = []
        for rank, mode in enumerate(modes, 1):
            processed = (_wavelet_garrote(mode, level, config.wavelet_threshold_scale)
                         if rank < first_correlated
                         else roughness_solver(mode))
            output += processed
            if trace is not None:
                trace["processed_imfs"].append(np.asarray(processed).copy())
        if trace is not None:
            trace["output_window"] = output.copy()
        if not np.isfinite(output).all():
            raise ArithmeticError("non-finite processed axis")
        return AxisResult(float(output[-1]), "ACTIVE", j_count,
                          first_correlated, reconstruction_error)
    except Exception as exc:  # One axis must not stop the other five axes.
        return AxisResult(float(x[-1]), "PROCESSING_BYPASS", error=f"{type(exc).__name__}: {exc}")


class CausalCeemdDenoiser:
    def __init__(self, config: CeemdConfig | None = None):
        self.config = config or CeemdConfig()
        self._solver = None
        self.reset()

    def reset(self) -> None:
        n = self.config.window_samples
        self.samples: deque[ImuSample] = deque(maxlen=n)
        self.noise: list[list[deque[float]]] = [[deque(maxlen=n) for _ in range(self.config.noise_pairs)]
                                                for _ in range(6)]
        self.rng = [[np.random.Generator(np.random.PCG64(self.config.seed_base + 100 * a + k))
                      for k in range(self.config.noise_pairs)] for a in range(6)]
        self.previous_stamp: float | None = None

    def _append(self, sample: ImuSample) -> None:
        self.samples.append(sample)
        for a in range(6):
            for k in range(self.config.noise_pairs):
                self.noise[a][k].append(float(self.rng[a][k].standard_normal()))
        self.previous_stamp = sample.stamp_s

    def process(self, sample: ImuSample) -> ProcessResult:
        start = time.perf_counter()
        try:
            sample.validate()
            if self.previous_stamp is not None and sample.stamp_s <= self.previous_stamp:
                raise ContractError("IMU timestamp is duplicated or decreasing")
        except (ContractError, TypeError, ValueError) as exc:
            self.reset()
            return ProcessResult(None, "REJECTED_INPUT", {},
                                 (time.perf_counter() - start) * 1000, str(exc))

        dt = None if self.previous_stamp is None else sample.stamp_s - self.previous_stamp
        if dt is not None and abs(dt - 1 / self.config.sample_rate_hz) > (
                self.config.rate_tolerance / self.config.sample_rate_hz):
            self.reset()
            self._append(sample)
            axes = {name: AxisResult(value, "RATE_GAP_BYPASS")
                    for name, value in zip(AXES, sample.values)}
            return ProcessResult(sample, "RATE_GAP_BYPASS", axes,
                                 (time.perf_counter() - start) * 1000)

        self._append(sample)
        if len(self.samples) < self.config.window_samples:
            axes = {name: AxisResult(value, "WARMUP_BYPASS")
                    for name, value in zip(AXES, sample.values)}
            return ProcessResult(sample, "WARMUP_BYPASS", axes,
                                 (time.perf_counter() - start) * 1000)

        if self._solver is None:
            try:
                self._solver = _roughness_solver(self.config.window_samples,
                                                 self.config.roughness_alpha)
            except Exception:
                # denoise_axis will record the axis-level processing error.
                pass
        window = np.asarray([s.values for s in self.samples], dtype=np.float64)
        axes = {}
        for a, name in enumerate(AXES):
            z = np.asarray([list(series) for series in self.noise[a]], dtype=np.float64)
            axes[name] = denoise_axis(window[:, a], z, self.config, self._solver)
        output = ImuSample(sample.stamp_s, tuple(axes[name].value for name in AXES),
                           sample.feature_names, sample.units, sample.frame)
        validate_denoiser_output(sample, output)
        status = "ACTIVE" if all(axis.status == "ACTIVE" for axis in axes.values()) else "AXIS_BYPASS"
        return ProcessResult(output, status, axes,
                             (time.perf_counter() - start) * 1000)
