# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""实现坐标变换、点与位姿转换、变换求逆和组合。"""

import numpy as np
from scipy.spatial.transform import Rotation


def rigid_matrix(transform: np.ndarray) -> np.ndarray:
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("expected a finite 4x4 rigid transform")
    rotation_matrix = matrix[:3, :3]
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
        and np.allclose(rotation_matrix.T @ rotation_matrix, np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(rotation_matrix), 1, atol=1e-6)
    ):
        raise ValueError("expected an SE(3) transform (proper rotation, no scaling)")
    return matrix


def transform_vectors(transform: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """旋转方向或位移向量，不施加平移。"""
    matrix = rigid_matrix(transform)
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("expected finite vectors with shape (..., 3)")
    return values @ matrix[:3, :3].T


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """变换单个点或批量点，包含平移。"""
    matrix = rigid_matrix(transform)
    return transform_vectors(matrix, points) + matrix[:3, 3]


def transform_pose(transform: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """变换位置与 xyzw 四元数位姿，不修改输入。"""
    matrix = rigid_matrix(transform)
    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("expected a finite xyz+xyzw pose with shape (7,)")
    if np.linalg.norm(values[3:]) < 1e-12:
        raise ValueError("pose quaternion must be nonzero")
    orientation = Rotation.from_matrix(matrix[:3, :3]) * Rotation.from_quat(values[3:])
    return np.concatenate([transform_points(matrix, values[:3]), orientation.as_quat()])


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """计算坐标变换矩阵的逆变换。"""
    matrix = rigid_matrix(transform)
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def compose_transforms(target_from_intermediate: np.ndarray, intermediate_from_source: np.ndarray) -> np.ndarray:
    """按中间坐标系连接两个变换矩阵。"""
    return rigid_matrix(target_from_intermediate) @ rigid_matrix(intermediate_from_source)
