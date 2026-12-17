#!/usr/bin/env python3
"""Run a minimal InEKF-style IMU/GNSS smoke test on decoded SBG data.

This is not the final DRIFT C++ estimator. It verifies that the extracted SBG
samples can drive the core estimator loop shape:

  IMU propagation -> GNSS position correction -> finite odometry-like state
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

try:
    from sbg_ecom import GnssPositionSample, ImuSample, ReplayEventType, load_replay_events
except ModuleNotFoundError:
    from tools.sbg_ecom import GnssPositionSample, ImuSample, ReplayEventType, load_replay_events


WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3
GRAVITY_ENU = np.array([0.0, 0.0, 9.80665])


@dataclass
class SmokeResult:
    imu_updates: int
    gnss_updates: int
    final_time: float
    final_position: np.ndarray
    final_velocity: np.ndarray
    max_position_norm: float
    max_velocity_norm: float
    gyro_bias: np.ndarray
    accel_bias: np.ndarray


@dataclass
class StaticBiasEstimate:
    sample_count: int
    duration: float
    gyro_bias: np.ndarray
    accel_bias: np.ndarray


def lla_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    return np.array(
        [
            (n + alt_m) * cos_lat * math.cos(lon),
            (n + alt_m) * cos_lat * math.sin(lon),
            (n * (1.0 - WGS84_E2) + alt_m) * sin_lat,
        ]
    )


def ecef_to_enu(delta_ecef: np.ndarray, ref_lat_deg: float, ref_lon_deg: float) -> np.ndarray:
    lat = math.radians(ref_lat_deg)
    lon = math.radians(ref_lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    transform = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ]
    )
    return transform @ delta_ecef


def gnss_to_enu(sample: GnssPositionSample, reference: GnssPositionSample) -> np.ndarray:
    ref_ecef = lla_to_ecef(reference.latitude, reference.longitude, reference.altitude)
    ecef = lla_to_ecef(sample.latitude, sample.longitude, sample.altitude)
    return ecef_to_enu(ecef - ref_ecef, reference.latitude, reference.longitude)


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(phi: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(phi))
    if angle < 1e-12:
        return np.eye(3) + skew(phi)
    axis_skew = skew(phi / angle)
    return (
        np.eye(3)
        + math.sin(angle) * axis_skew
        + (1.0 - math.cos(angle)) * (axis_skew @ axis_skew)
    )


class MinimalInekfSmoke:
    def __init__(
        self,
        first_imu: ImuSample,
        first_gnss: GnssPositionSample,
        gyro_bias: np.ndarray | None = None,
        accel_bias: np.ndarray | None = None,
    ):
        self.time = first_imu.stamp
        self.rotation = initial_rotation_from_accel(first_imu)
        self.velocity = np.zeros(3)
        self.position = gnss_to_enu(first_gnss, first_gnss)
        self.gyro_bias = np.zeros(3) if gyro_bias is None else gyro_bias
        self.accel_bias = np.zeros(3) if accel_bias is None else accel_bias
        self.position_gain = 0.35
        self.max_position_norm = 0.0
        self.max_velocity_norm = 0.0

    def propagate(self, sample: ImuSample) -> None:
        dt = sample.stamp - self.time
        if dt <= 0.0 or dt > 1.0:
            self.time = sample.stamp
            return

        omega = np.array([sample.wx, sample.wy, sample.wz]) - self.gyro_bias
        accel_body = np.array([sample.ax, sample.ay, sample.az]) - self.accel_bias

        self.rotation = self.rotation @ so3_exp(omega * dt)
        accel_world = self.rotation @ accel_body + GRAVITY_ENU
        self.position = self.position + self.velocity * dt + 0.5 * accel_world * dt * dt
        self.velocity = self.velocity + accel_world * dt
        self.time = sample.stamp
        self._track_bounds()

    def correct_position(self, measured_position: np.ndarray, stamp: float) -> None:
        residual = measured_position - self.position
        self.position = self.position + self.position_gain * residual
        if stamp > self.time:
            self.time = stamp
        self._track_bounds()

    def _track_bounds(self) -> None:
        self.max_position_norm = max(self.max_position_norm, float(np.linalg.norm(self.position)))
        self.max_velocity_norm = max(self.max_velocity_norm, float(np.linalg.norm(self.velocity)))


def initial_rotation_from_accel(sample: ImuSample) -> np.ndarray:
    accel = np.array([sample.ax, sample.ay, sample.az])
    norm = np.linalg.norm(accel)
    if norm < 1e-9:
        return np.eye(3)

    measured_down = accel / norm
    target_down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(measured_down, target_down)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-9:
        return np.eye(3)
    angle = math.atan2(axis_norm, float(np.dot(measured_down, target_down)))
    return so3_exp(axis / axis_norm * angle)


def estimate_static_bias(imu_samples: list[ImuSample], duration: float = 10.0) -> StaticBiasEstimate:
    if not imu_samples:
        raise RuntimeError("No IMU samples available for bias estimation.")

    start = imu_samples[0].stamp
    window = [sample for sample in imu_samples if sample.stamp - start <= duration]
    if not window:
        window = [imu_samples[0]]

    gyro_values = np.array([[sample.wx, sample.wy, sample.wz] for sample in window])
    accel_values = np.array([[sample.ax, sample.ay, sample.az] for sample in window])
    gyro_bias = gyro_values.mean(axis=0)
    accel_mean = accel_values.mean(axis=0)

    mean_sample = ImuSample(
        timestamp_us=window[0].timestamp_us,
        stamp=window[0].stamp,
        status=window[0].status,
        wx=float(gyro_bias[0]),
        wy=float(gyro_bias[1]),
        wz=float(gyro_bias[2]),
        ax=float(accel_mean[0]),
        ay=float(accel_mean[1]),
        az=float(accel_mean[2]),
        source="STATIC_BIAS_WINDOW_MEAN",
    )
    rotation = initial_rotation_from_accel(mean_sample)
    expected_accel_body = rotation.T @ (-GRAVITY_ENU)
    accel_bias = accel_mean - expected_accel_body

    return StaticBiasEstimate(
        sample_count=len(window),
        duration=window[-1].stamp - window[0].stamp if len(window) > 1 else 0.0,
        gyro_bias=gyro_bias,
        accel_bias=accel_bias,
    )


def run_smoke_test(
    path: Path,
    estimate_bias: bool = False,
    bias_window_s: float = 10.0,
) -> SmokeResult:
    events = load_replay_events(path)
    imu_samples = [event.sample for event in events if event.event_type == ReplayEventType.IMU]
    gnss_samples = [
        event.sample
        for event in events
        if event.event_type == ReplayEventType.GNSS_POSITION and event.sample.is_solution_computed
    ]

    if not imu_samples:
        raise RuntimeError("No IMU samples were decoded.")
    if not gnss_samples:
        raise RuntimeError("No valid GNSS position samples were decoded.")

    reference = gnss_samples[0]
    bias = estimate_static_bias(imu_samples, bias_window_s) if estimate_bias else None
    estimator = MinimalInekfSmoke(
        imu_samples[0],
        reference,
        gyro_bias=bias.gyro_bias if bias else None,
        accel_bias=bias.accel_bias if bias else None,
    )
    gnss_index = 0
    imu_updates = 0
    gnss_updates = 0

    for imu in imu_samples:
        estimator.propagate(imu)
        imu_updates += 1
        while gnss_index < len(gnss_samples) and gnss_samples[gnss_index].stamp <= imu.stamp:
            position = gnss_to_enu(gnss_samples[gnss_index], reference)
            estimator.correct_position(position, gnss_samples[gnss_index].stamp)
            gnss_updates += 1
            gnss_index += 1

    while gnss_index < len(gnss_samples):
        position = gnss_to_enu(gnss_samples[gnss_index], reference)
        estimator.correct_position(position, gnss_samples[gnss_index].stamp)
        gnss_updates += 1
        gnss_index += 1

    result = SmokeResult(
        imu_updates=imu_updates,
        gnss_updates=gnss_updates,
        final_time=estimator.time,
        final_position=estimator.position,
        final_velocity=estimator.velocity,
        max_position_norm=estimator.max_position_norm,
        max_velocity_norm=estimator.max_velocity_norm,
        gyro_bias=estimator.gyro_bias,
        accel_bias=estimator.accel_bias,
    )

    if not np.isfinite(result.final_position).all() or not np.isfinite(result.final_velocity).all():
        raise RuntimeError("Estimator produced non-finite state values.")
    if result.gnss_updates == 0:
        raise RuntimeError("No GNSS corrections were applied.")
    if result.max_position_norm > 100.0:
        raise RuntimeError(f"Position drift exceeded smoke-test limit: {result.max_position_norm:.3f} m")

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a minimal InEKF-style smoke test.")
    parser.add_argument("input", type=Path, help="Input parsed SBG JSON or sbgECom binary log.")
    parser.add_argument(
        "--estimate-static-bias",
        action="store_true",
        help="Estimate initial IMU bias from the first static window.",
    )
    parser.add_argument(
        "--bias-window-s",
        type=float,
        default=10.0,
        help="Static window duration used for bias estimation.",
    )
    args = parser.parse_args()

    result = run_smoke_test(
        args.input,
        estimate_bias=args.estimate_static_bias,
        bias_window_s=args.bias_window_s,
    )
    print(f"IMU propagation updates: {result.imu_updates}")
    print(f"GNSS position corrections: {result.gnss_updates}")
    print(f"Final time: {result.final_time:.6f}s")
    print(
        "Final position ENU m: "
        f"({result.final_position[0]:.6f}, {result.final_position[1]:.6f}, {result.final_position[2]:.6f})"
    )
    print(
        "Final velocity ENU m/s: "
        f"({result.final_velocity[0]:.6f}, {result.final_velocity[1]:.6f}, {result.final_velocity[2]:.6f})"
    )
    print(f"Max position norm: {result.max_position_norm:.6f} m")
    print(f"Max velocity norm: {result.max_velocity_norm:.6f} m/s")
    print(
        "Gyro bias rad/s: "
        f"({result.gyro_bias[0]:.9f}, {result.gyro_bias[1]:.9f}, {result.gyro_bias[2]:.9f})"
    )
    print(
        "Accel bias m/s^2: "
        f"({result.accel_bias[0]:.9f}, {result.accel_bias[1]:.9f}, {result.accel_bias[2]:.9f})"
    )
    print("Smoke test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
