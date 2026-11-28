# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""扩展双臂控制环境，采集彩色图、深度图和相机内参。"""

from __future__ import annotations
import copy
import queue
from dataclasses import replace
from typing import Any
import cv2
import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register
from environments.real_world.franka.robot_observations.arm_camera_observations import realsense_color_intrinsics
from harnessvla.robot_runtime import Camera, CameraInfo, DualFrankaTCPEnv, RealSenseCamera, build_stack

camera_frame_timeout_s = 0.5
realsense_backend = "harnessvla_realsense"


@Camera.register(realsense_backend)
class HarnessVLARealSenseCamera(RealSenseCamera):
    """通过已有相机 SDK 连接读取投影数据。"""

    def get_color_intrinsics(self) -> dict[str, Any]:
        """在持有相机的节点读取可序列化内参。"""
        return realsense_color_intrinsics(self)


class HarnessVLADualFrankaEnv(DualFrankaTCPEnv):
    """保留策略观测，并保存未裁剪 RGB-D 供感知使用。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._harnessvla_camera_snapshot: dict[str, dict[str, np.ndarray]] | None = None
        super().__init__(*args, **kwargs)

    def _camera_infos(self) -> list[CameraInfo]:
        # A public method on this driver is also forwarded by the remote
        # camera handle; SDK profile objects themselves cannot cross that boundary.
        return [replace(info, camera_type=realsense_backend) if info.camera_type == "realsense" else info for info in super()._camera_infos()]

    def _get_camera_observation(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """一次采集供策略和感知共用，使旧原始数据失效。"""
        self._harnessvla_camera_snapshot = None
        frames: dict[str, np.ndarray] = {}
        depths: dict[str, np.ndarray] = {}
        raw_frames: dict[str, np.ndarray] = {}
        raw_depths: dict[str, np.ndarray] = {}
        display_frames: dict[str, np.ndarray] = {}
        all_fresh = True

        for name, camera in self._cameras.items():
            try:
                reading = camera.get_observation(timeout=camera_frame_timeout_s, max_age=camera_frame_timeout_s)
            except queue.Empty:
                # Preserve the policy fallback during camera recovery, but
                # never present its old image as a fresh projection observation.
                cached = self._last_camera_frame.get(name)
                if cached is None:
                    raise RuntimeError(f"Camera {name} stalled with no cached frame to fall back to.") from None
                self._logger.error("Camera %s stalled; using the last frame.", name)
                reading = cached
                all_fresh = False

            raw_frames[name] = reading["frame"][..., ::-1].copy()
            reshape_size = self.observation_space["frames"][name].shape[:2][::-1]
            cropped, resized = self._crop_frame(reading["frame"], reshape_size)
            frames[name] = resized[..., ::-1]
            display_frames[name] = resized
            display_frames[f"{name}_full"] = cropped
            if "depth" in reading:
                raw_depths[name] = reading["depth"].copy()
                _, depths[name] = self._crop_frame(reading["depth"], reshape_size, interpolation=cv2.INTER_NEAREST)
            self._last_camera_frame[name] = reading

        self.camera_player.put_frame(display_frames)
        if all_fresh:
            self._harnessvla_camera_snapshot = {"raw_frames": raw_frames, "raw_depths": raw_depths}
        return frames, depths

    def get_raw_camera_metadata(self) -> dict[str, dict[str, Any]]:
        """描述未裁剪完整快照和支持的标定方式。"""
        if self.config.is_dummy:
            return {}
        snapshot = self._harnessvla_camera_snapshot
        if snapshot is None:
            raise RuntimeError("No fresh complete camera snapshot; acquire an observation first.")
        metadata = {}
        for name, camera in self._cameras.items():
            info = camera.camera_info
            depth = snapshot["raw_depths"].get(name)
            intrinsics = camera.get_color_intrinsics() if isinstance(camera, HarnessVLARealSenseCamera) else None
            frame = snapshot["raw_frames"][name]
            height, width = frame.shape[:2]
            metadata[name] = {
                "name": name,
                "serial_number": info.serial_number,
                "camera_type": "realsense" if info.camera_type == realsense_backend else info.camera_type,
                "raw_resolution": [width, height],
                "output_resolution": [width, height],
                "crop_bounds_xyxy": [0, 0, width, height],
                "crop_region": None,
                "depth_scale": float(camera.depth_scale),
                "depth_unit": "m" if depth is not None else None,
                "depth_aligned_to_color": bool(info.enable_depth),
                "extrinsic_cam2base": None,
                "extrinsic_cam2ee": None,
                "raw_color_intrinsics": intrinsics,
                "intrinsic_K": (
                    [[intrinsics["fx"], 0.0, intrinsics["ppx"]], [0.0, intrinsics["fy"], intrinsics["ppy"]], [0.0, 0.0, 1.0]]
                    if intrinsics is not None
                    else None
                ),
                "depth_enabled": bool(info.enable_depth),
                "depth_available": depth is not None,
                "projection_supported": depth is not None and intrinsics is not None,
                "rgb_shape": list(frame.shape),
                "depth_shape": None if depth is None else list(depth.shape),
            }
        return metadata

    def get_raw_camera_snapshot(self) -> dict[str, Any]:
        """复制上次采集，模拟模式返回空图像视图。"""
        if self.config.is_dummy:
            return {"raw_frames": {}, "raw_depths": {}, "camera_meta": {}}
        raw_camera_metadata = self.get_raw_camera_metadata()
        return {**copy.deepcopy(self._harnessvla_camera_snapshot), "camera_meta": raw_camera_metadata}


def create_harnessvla_dual_franka_env(override_cfg: dict, worker_info: object, robot_info: object, env_idx: int, env_cfg: dict) -> gym.Env:
    """使用标准环境封装创建双臂 Franka 适配器。"""
    environment = HarnessVLADualFrankaEnv(override_cfg=override_cfg, worker_info=worker_info, robot_info=robot_info, env_idx=env_idx)
    try:
        return build_stack(environment, env_cfg)
    except BaseException:
        environment.close()
        raise


def register_harnessvla_dual_franka_env() -> None:
    """向 Gymnasium 注册双臂 Franka 适配器。"""
    if "HarnessVLADualFrankaTCPEnv-v1" not in gym.registry:
        register(
            id="HarnessVLADualFrankaTCPEnv-v1",
            entry_point="environments.real_world.dual_franka.robot_observations.dual_arm_camera_observations:create_harnessvla_dual_franka_env",
        )
