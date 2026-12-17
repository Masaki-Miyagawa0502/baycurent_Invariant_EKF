#!/usr/bin/env python3
"""SBG EKF_QUAT coordinate-convention helpers.

The SBG documentation confirms the quaternion order as W, X, Y, Z, but the
navigation/body frame mapping still has to be selected for this dataset.  This
module keeps that selection explicit and reusable by the identification and
evaluation tools.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


NED_TO_ENU = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)
IDENTITY = np.eye(3)
FRD_TO_FLU = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class AttitudeConvention:
    name: str
    raw_direction: str
    nav_frame: str
    body_frame: str
    world_from_nav: np.ndarray
    drift_body_from_sbg_body: np.ndarray


def available_conventions() -> list[AttitudeConvention]:
    conventions: list[AttitudeConvention] = []
    for raw_direction in ("body_to_nav", "nav_to_body"):
        for nav_frame, world_from_nav in (
            ("ENU", IDENTITY),
            ("NED", NED_TO_ENU),
        ):
            for body_frame, drift_body_from_sbg_body in (
                ("FLU", IDENTITY),
                ("FRD", FRD_TO_FLU),
            ):
                conventions.append(
                    AttitudeConvention(
                        name=f"{raw_direction}__nav_{nav_frame}_to_world_ENU__body_{body_frame}_to_FLU",
                        raw_direction=raw_direction,
                        nav_frame=nav_frame,
                        body_frame=body_frame,
                        world_from_nav=world_from_nav,
                        drift_body_from_sbg_body=drift_body_from_sbg_body,
                    )
                )
    return conventions


def get_convention(name: str) -> AttitudeConvention | None:
    for convention in available_conventions():
        if convention.name == name:
            return convention
    return None


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / norm


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    m = matrix
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    return quat_normalize(np.array([qw, qx, qy, qz], dtype=float))


def yaw_offset_matrix_enu(offset_deg: float) -> np.ndarray:
    yaw = math.radians(offset_deg)
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def convert_sbg_quat_to_drift_matrix(
    q_wxyz: np.ndarray,
    convention: AttitudeConvention,
    yaw_offset_deg: float = 0.0,
) -> np.ndarray:
    raw = quat_to_matrix(q_wxyz)
    sbg_nav_from_sbg_body = raw if convention.raw_direction == "body_to_nav" else raw.T
    sbg_body_from_drift_body = convention.drift_body_from_sbg_body.T
    converted = (
        convention.world_from_nav
        @ sbg_nav_from_sbg_body
        @ sbg_body_from_drift_body
    )
    return yaw_offset_matrix_enu(yaw_offset_deg) @ converted


def convert_sbg_quat_to_drift_quat(
    q_wxyz: np.ndarray,
    convention: AttitudeConvention,
    yaw_offset_deg: float = 0.0,
) -> np.ndarray:
    return matrix_to_quat(convert_sbg_quat_to_drift_matrix(q_wxyz, convention, yaw_offset_deg))


def transform_sbg_body_vector_to_drift_body(vector: np.ndarray, convention: AttitudeConvention) -> np.ndarray:
    return convention.drift_body_from_sbg_body @ vector


def matrix_to_rpy_enu_flu(matrix: np.ndarray) -> tuple[float, float, float]:
    roll = math.atan2(matrix[2, 1], matrix[2, 2])
    pitch = math.atan2(-matrix[2, 0], math.sqrt(matrix[2, 1] ** 2 + matrix[2, 2] ** 2))
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return roll, pitch, yaw


def quat_to_rpy_enu_flu(q_wxyz: np.ndarray) -> tuple[float, float, float]:
    return matrix_to_rpy_enu_flu(quat_to_matrix(q_wxyz))


def heading_from_world_body_matrix(matrix: np.ndarray) -> float:
    body_x_world = matrix[:, 0]
    heading = math.degrees(math.atan2(body_x_world[0], body_x_world[1]))
    return heading % 360.0


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0
