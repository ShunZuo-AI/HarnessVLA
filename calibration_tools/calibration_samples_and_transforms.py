# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""标定工具共用的输入校验、几何变换、误差统计和文件读写。"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

Array = NDArray[np.float64]
Record = dict[str, Any]
METHODS = ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS")


def check_opencv() -> None:
    """检查采集和标定所需的 OpenCV 接口。"""
    import cv2

    required = (
        "aruco.CharucoBoard",
        "aruco.CharucoParameters",
        "aruco.CharucoDetector",
        "aruco.getPredefinedDictionary",
        "solvePnP",
        "Rodrigues",
        "projectPoints",
        "calibrateHandEye",
    ) + tuple("CALIB_HAND_EYE_" + method for method in METHODS)
    missing = []
    for name in required:
        value = cv2
        for part in name.split("."):
            value = getattr(value, part, None)
            if value is None:
                missing.append(name)
                break
    if missing:
        raise RuntimeError(f"OpenCV {cv2.__version__} lacks APIs: {', '.join(missing)}. Install calibration_tools/requirements.txt in a separate env.")


def rigid_transform(value: ArrayLike, name: str = "transform") -> Array:
    """校验有限 SE(3) 矩阵，不修正旋转部分。"""
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4 x 4 matrix")
    rotation = matrix[:3, :3]
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
        and np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5)
        and np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError(f"{name} must contain a proper rotation and homogeneous last row")
    return matrix


def transform(state: Record) -> Array:
    """解码 libfranka 列优先的末端位姿。"""
    return rigid_transform(np.asarray(state["O_T_EE"]).reshape(4, 4, order="F"), "O_T_EE")


def check_state(state: Record) -> None:
    """拒绝运动中、非空闲、出错或格式错误的机器人状态。"""
    if state["robot_mode"] != 1 or state["has_errors"]:
        raise ValueError("Robot must be Idle and free of errors before sampling")
    velocity = np.asarray(state["dq"], dtype=float)
    if velocity.shape != (7,) or not np.isfinite(velocity).all():
        raise ValueError("Robot dq must contain seven finite joint velocities")
    if np.max(np.abs(velocity)) > 0.015:
        raise ValueError("Robot is still moving; release manual guidance and wait")
    transform(state)
    rigid_transform(np.asarray(state["F_T_EE"]).reshape(4, 4, order="F"), "F_T_EE")


def delta(first: Array, second: Array) -> tuple[float, float]:
    """计算相对平移和旋转，单位为米和弧度。"""
    return (float(np.linalg.norm(first[:3, 3] - second[:3, 3])), float(Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()))


def mean_pose(poses: Array) -> Array:
    """计算非空位姿集合的平均平移与旋转。"""
    if len(poses) == 0:
        raise ValueError("Cannot average an empty pose collection")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix()
    result[:3, 3] = poses[:, :3, 3].mean(axis=0)
    return result


def errors(poses: Array, reference: Array) -> tuple[Array, Array]:
    """返回毫米平移误差和角度旋转误差。"""
    return (
        np.linalg.norm(poses[:, :3, 3] - reference[:3, 3], axis=1) * 1000,
        np.rad2deg(Rotation.from_matrix(reference[:3, :3].T @ poses[:, :3, :3]).magnitude()),
    )


def stats(values: ArrayLike) -> Record:
    """汇总有限数值向量，避免输出 NaN。"""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Statistics require a nonempty finite vector")
    return {"rms": float(np.sqrt(np.mean(array**2))), "max": float(array.max()), "values": array.tolist()}


def write_json(path: Path, value: Record) -> None:
    """写入 UTF-8 JSON，拒绝非有限浮点值。"""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_camera(camera: Record, reference: Record) -> None:
    """校验相机标识、分辨率和内参一致。"""
    for key in ("serial", "width", "height", "distortion_model"):
        if camera[key] != reference[key]:
            raise ValueError(f"Camera {key} changed relative to the reference sample")
    for key in ("K", "distortion"):
        current = np.asarray(camera[key], dtype=float)
        expected = np.asarray(reference[key], dtype=float)
        if current.shape != expected.shape or not np.isfinite(current).all() or not np.allclose(current, expected, rtol=0, atol=1e-8):
            raise ValueError(f"Camera {key} changed or contains invalid values")
    intrinsic = np.asarray(camera["K"], dtype=float)
    if intrinsic.shape != (3, 3) or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Camera K must be 3 x 3 with positive focal lengths")


def load_candidate(path: Path) -> Record:
    """仅在报告与原始样本一致时加载标定候选。"""
    candidate = json.loads(path.read_text(encoding="utf-8"))
    report = json.loads((path.parent / "quality_report.json").read_text(encoding="utf-8"))
    if any(data.get("status") != "candidate_requires_independent_validation" for data in (candidate, report)):
        raise ValueError("Training report is not a successful candidate fit")
    for key in ("arm", "calibration_mode", "sample_count", "selected_method"):
        if candidate.get(key) != report.get(key):
            raise ValueError(f"Candidate and quality report disagree on {key}")
    if candidate.get("camera_serial") != report.get("serial"):
        raise ValueError("Candidate camera serial differs from the quality report")
    files = sorted(path.parent.glob("sample_*/sample.json"))
    actual_hashes = {str(file.relative_to(path.parent)): hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    if len(files) < 10 or len(files) != candidate["sample_count"] or actual_hashes != report["source_hashes"]:
        raise ValueError("Training samples changed since the candidate was fitted")
    if candidate["calibration_mode"] != "eye_to_hand" or candidate["arm"] not in ("left", "right"):
        raise ValueError("Candidate must describe fixed-camera calibration")
    selected = report["methods"][candidate["selected_method"]]
    for key in (f"T_{candidate['arm']}_base_camera", "T_ee_board"):
        if not np.allclose(rigid_transform(candidate[key]), rigid_transform(selected[key]), rtol=0, atol=1e-8):
            raise ValueError(f"Candidate {key} differs from the selected fit")
    return candidate
