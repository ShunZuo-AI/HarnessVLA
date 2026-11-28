# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 RealSense 深度像素反投影，并处理相机畸变系数。"""

from functools import lru_cache
import numpy as np


@lru_cache(maxsize=6)
def _rays(height: int, width: int, k: tuple, model: str, coeffs: tuple) -> np.ndarray:
    intrinsic = np.array(k).reshape(3, 3)
    if not np.isfinite(intrinsic).all() or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("active camera intrinsic_K must be finite with positive focal lengths")
    model = model.rsplit(".", 1)[-1].strip().lower().replace(" ", "_")
    if model in {"none", "0"} and not any(coeffs):
        rows, columns = np.mgrid[:height, :width]
        rays = np.stack(((columns - intrinsic[0, 2]) / intrinsic[0, 0], (rows - intrinsic[1, 2]) / intrinsic[1, 1], np.ones((height, width))), axis=-1)
    else:
        try:
            import pyrealsense2 as rs
        except ImportError as exception:
            raise RuntimeError("Install pyrealsense2 in the HarnessVLA Agent environment for distorted-camera world projection") from exception
        if model == "modified_brown_conrady":
            raise ValueError("RealSense cannot deproject modified_brown_conrady color directly; rectify the stream first")
        known_models = {"none", "inverse_brown_conrady", "brown_conrady", "ftheta", "kannala_brandt4"}
        if model not in known_models:
            raise ValueError(f"unsupported RealSense distortion model {model!r}")
        intrinsics = rs.intrinsics()
        intrinsics.width, intrinsics.height = width, height
        intrinsics.fx, intrinsics.fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        intrinsics.ppx, intrinsics.ppy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
        intrinsics.model, intrinsics.coeffs = (getattr(rs.distortion, model), list(coeffs))
        rays = np.asarray([rs.rs2_deproject_pixel_to_point(intrinsics, [column, row], 1.0) for row in range(height) for column in range(width)]).reshape(
            height, width, 3
        )
    rays = rays.astype(np.float32)
    rays.setflags(write=False)
    return rays


def world_from_depth(depth_metric, camera_meta: dict) -> np.ndarray:
    depth = np.asarray(depth_metric, dtype=np.float32)
    height, width = int(camera_meta["height"]), int(camera_meta["width"])
    if depth.shape != (height, width):
        raise ValueError(f"depth shape {depth.shape} differs from active profile {(height, width)}")
    transform = np.asarray(camera_meta["cam2world_cv"], dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("cam2world_cv must be a finite 4x4 transform")
    if camera_meta.get("projection_valid") is False:
        raise ValueError(camera_meta.get("projection_limitation", "frame and FK are not aligned"))
    intrinsic = np.asarray(camera_meta["intrinsic_K"], dtype=np.float64)
    if intrinsic.shape != (3, 3):
        raise ValueError("intrinsic_K must be 3x3")
    coeffs = np.asarray(camera_meta.get("distortion_coeffs", [0.0] * 5), dtype=np.float64)
    if coeffs.shape != (5,) or not np.isfinite(coeffs).all():
        raise ValueError("distortion_coeffs must contain five finite values")
    model = camera_meta.get("distortion_model", "none" if not np.any(coeffs) else "unknown")
    rays = _rays(height, width, tuple(intrinsic.ravel()), str(model), tuple(coeffs))
    world = (rays * depth[..., None]) @ transform[:3, :3].T + transform[:3, 3]
    world[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return world.astype(np.float32)
