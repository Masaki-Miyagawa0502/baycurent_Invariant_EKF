#!/usr/bin/env python3
"""Build DRIFT-like IMU/Odom queues from decoded SBG samples.

The actual DRIFT C++ queue types are:

  std::queue<std::shared_ptr<ImuMeasurement<double>>>
  std::queue<std::shared_ptr<OdomMeasurement>>

This module mirrors the fields set through those C++ APIs so the interface
contract can be tested before compiling the ROS 2/DRIFT integration target.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from geodesy import gnss_to_enu
    from sbg_ecom import GnssPositionSample, ImuSample, ReplayEventType, load_replay_events
except ModuleNotFoundError:
    from pipeline.geodesy import gnss_to_enu
    from pipeline.sbg_ecom import GnssPositionSample, ImuSample, ReplayEventType, load_replay_events


@dataclass(frozen=True)
class DriftHeader:
    seq: int
    stamp: float
    frame_id: str


@dataclass(frozen=True)
class DriftImuMeasurement:
    header: DriftHeader
    angular_velocity: np.ndarray
    linear_acceleration: np.ndarray
    quaternion_wxyz: np.ndarray


@dataclass(frozen=True)
class DriftOdomMeasurement:
    header: DriftHeader
    translation: np.ndarray
    quaternion_wxyz: np.ndarray
    transformation: np.ndarray


@dataclass(frozen=True)
class DriftQueueBundle:
    imu_queue: list[DriftImuMeasurement]
    odom_queue: list[DriftOdomMeasurement]


def load_sbg_samples(path: Path) -> tuple[list[ImuSample], list[GnssPositionSample]]:
    events = load_replay_events(path)
    imu_samples = [event.sample for event in events if event.event_type == ReplayEventType.IMU]
    gnss_samples = [
        event.sample
        for event in events
        if event.event_type == ReplayEventType.GNSS_POSITION and event.sample.is_solution_computed
    ]
    return imu_samples, gnss_samples


def make_drift_imu_queue(
    samples: Iterable[ImuSample],
    frame_id: str = "sbg_imu",
) -> list[DriftImuMeasurement]:
    queue: list[DriftImuMeasurement] = []
    for seq, sample in enumerate(samples):
        queue.append(
            DriftImuMeasurement(
                header=DriftHeader(seq=seq, stamp=sample.stamp, frame_id=frame_id),
                angular_velocity=np.array([sample.wx, sample.wy, sample.wz], dtype=float),
                linear_acceleration=np.array([sample.ax, sample.ay, sample.az], dtype=float),
                quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
            )
        )
    return queue


def make_drift_odom_queue(
    samples: Iterable[GnssPositionSample],
    frame_id: str = "map",
) -> list[DriftOdomMeasurement]:
    sample_list = list(samples)
    if not sample_list:
        return []

    reference = sample_list[0]
    queue: list[DriftOdomMeasurement] = []
    for seq, sample in enumerate(sample_list):
        translation = gnss_to_enu(sample, reference)
        quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        transformation = np.eye(4)
        transformation[:3, :3] = np.eye(3)
        transformation[:3, 3] = translation
        queue.append(
            DriftOdomMeasurement(
                header=DriftHeader(seq=seq, stamp=sample.stamp, frame_id=frame_id),
                translation=translation,
                quaternion_wxyz=quaternion,
                transformation=transformation,
            )
        )
    return queue


def build_drift_queue_bundle(path: Path) -> DriftQueueBundle:
    imu_samples, gnss_samples = load_sbg_samples(path)
    return DriftQueueBundle(
        imu_queue=make_drift_imu_queue(imu_samples),
        odom_queue=make_drift_odom_queue(gnss_samples),
    )


def is_monotonic_non_decreasing(stamps: Iterable[float]) -> bool:
    previous: float | None = None
    for stamp in stamps:
        if previous is not None and stamp < previous:
            return False
        previous = stamp
    return True


def validate_drift_queue_bundle(bundle: DriftQueueBundle) -> list[str]:
    errors: list[str] = []
    if not bundle.imu_queue:
        errors.append("IMU queue is empty.")
    if not bundle.odom_queue:
        errors.append("Odom queue is empty.")

    if not is_monotonic_non_decreasing(item.header.stamp for item in bundle.imu_queue):
        errors.append("IMU queue timestamps are not monotonic.")
    if not is_monotonic_non_decreasing(item.header.stamp for item in bundle.odom_queue):
        errors.append("Odom queue timestamps are not monotonic.")

    for index, item in enumerate(bundle.imu_queue):
        if not np.isfinite(item.angular_velocity).all():
            errors.append(f"IMU angular velocity is non-finite at index {index}.")
            break
        if not np.isfinite(item.linear_acceleration).all():
            errors.append(f"IMU linear acceleration is non-finite at index {index}.")
            break

    for index, item in enumerate(bundle.odom_queue):
        if not np.isfinite(item.translation).all():
            errors.append(f"Odom translation is non-finite at index {index}.")
            break
        if not np.allclose(item.transformation[:3, 3], item.translation):
            errors.append(f"Odom transformation translation mismatch at index {index}.")
            break

    return errors


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build and validate DRIFT-like queues from SBG data.")
    parser.add_argument("input", type=Path, help="Input parsed SBG JSON or sbgECom binary log.")
    args = parser.parse_args()

    bundle = build_drift_queue_bundle(args.input)
    errors = validate_drift_queue_bundle(bundle)
    print(f"DRIFT IMUQueue size: {len(bundle.imu_queue)}")
    print(f"DRIFT OdomQueue size: {len(bundle.odom_queue)}")
    if bundle.imu_queue:
        first = bundle.imu_queue[0]
        print(
            "First IMU measurement: "
            f"t={first.header.stamp:.6f}s "
            f"w={tuple(first.angular_velocity)} "
            f"a={tuple(first.linear_acceleration)}"
        )
    if bundle.odom_queue:
        first = bundle.odom_queue[0]
        last = bundle.odom_queue[-1]
        print(f"First Odom ENU: {tuple(first.translation)}")
        print(f"Last Odom ENU: {tuple(last.translation)}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    print("DRIFT queue IF test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
