# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""franka 接入，扩展 RLinf 的真实机器人环境，提供 HarnessVLA 观测和配置行为。"""

from __future__ import annotations
import copy
from typing import Any
import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register
from harnessvla.robot_runtime import CameraInfo, FrankaEnv, RealSenseCamera, build_stack


def realsense_color_intrinsics(camera: RealSenseCamera) -> dict[str, Any]:
    """返回已连接 RealSense 彩色流内参。"""
    if not isinstance(camera, RealSenseCamera):
        raise TypeError(f"camera projection metadata requires RLinf RealSenseCamera, got {type(camera).__name__}")

    import pyrealsense2 as rs

    intrinsics = camera.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    return {
        "width": int(intrinsics.width),
        "height": int(intrinsics.height),
        "fx": float(intrinsics.fx),
        "fy": float(intrinsics.fy),
        "ppx": float(intrinsics.ppx),
        "ppy": float(intrinsics.ppy),
        "distortion_model": str(intrinsics.model),
        "coeffs": [float(value) for value in intrinsics.coeffs],
    }


class HarnessVLAFrankaEnv(FrankaEnv):
    """实现 HarnessVLA 真实 Franka 控制契约。"""

    def get_live_camera_observation(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """刷新机器人并返回处理后的 RGB-D 图像。"""
        if not self.config.is_dummy:
            self._franka_state = self._read_robot()
        observation = self._get_observation()
        return observation.get("frames", {}), observation.get("depths", {})

    @staticmethod
    def _crop_bounds(*, width: int, height: int, crop_region: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
        """返回 RLinf 缩放前使用的相机裁剪区域。"""
        if crop_region is not None:
            top, left, bottom, right = crop_region
            return (int(width * left), int(height * top), int(width * right), int(height * bottom))
        crop_size = min(height, width)
        x1 = (width - crop_size) // 2
        y1 = (height - crop_size) // 2
        return x1, y1, x1 + crop_size, y1 + crop_size

    @classmethod
    def _camera_projection_metadata(
        cls, *, camera_info: CameraInfo, raw_intrinsics: dict[str, Any], output_size: tuple[int, int], depth_scale: float, depth_enabled: bool
    ) -> dict[str, Any]:
        """描述 RLinf 相机观测的图像变换。"""
        raw_width = raw_intrinsics["width"]
        raw_height = raw_intrinsics["height"]
        x1, y1, x2, y2 = cls._crop_bounds(width=raw_width, height=raw_height, crop_region=camera_info.crop_region)
        output_width, output_height = output_size
        scale_x = output_width / float(x2 - x1)
        scale_y = output_height / float(y2 - y1)
        metadata = {
            "name": camera_info.name,
            "serial_number": camera_info.serial_number,
            "camera_type": camera_info.camera_type,
            "raw_resolution": [raw_width, raw_height],
            "output_resolution": [output_width, output_height],
            "crop_bounds_xyxy": [x1, y1, x2, y2],
            "crop_region": (list(camera_info.crop_region) if camera_info.crop_region is not None else None),
            "depth_scale": depth_scale,
            "depth_aligned_to_color": depth_enabled,
            "extrinsic_cam2base": None,
            "extrinsic_cam2ee": None,
            "raw_color_intrinsics": raw_intrinsics,
            "intrinsic_K": [
                [raw_intrinsics["fx"] * scale_x, 0.0, (raw_intrinsics["ppx"] - x1) * scale_x],
                [0.0, raw_intrinsics["fy"] * scale_y, (raw_intrinsics["ppy"] - y1) * scale_y],
                [0.0, 0.0, 1.0],
            ],
        }
        return metadata

    def get_camera_metadata(self) -> dict[str, Any]:
        """返回与输出 RGB-D 观测匹配的投影数据。"""
        cameras = {}
        for camera in self._cameras.values():
            info = camera.camera_info
            raw_intrinsics = realsense_color_intrinsics(camera)
            output_height, output_width = self.observation_space["frames"][info.name].shape[:2]
            cameras[info.name] = self._camera_projection_metadata(
                camera_info=info,
                raw_intrinsics=raw_intrinsics,
                output_size=(int(output_width), int(output_height)),
                depth_scale=float(camera.depth_scale),
                depth_enabled=bool(info.enable_depth),
            )
        return {
            "source": "rlinf_franka_env",
            "image_coordinate_convention": "pixel [u, v] maps to array [v, u]",
            "depth_unit": "m",
            "depth_aligned_to_color": bool(self.config.enable_camera_depth),
            "cameras": cameras,
        }

    def go_to_rest(self, joint_reset: bool = False) -> None:
        """先抬离工作区，再移动到重置位姿。"""
        self._end_effector_action(np.array([-1.0]))
        self._franka_state = self._read_robot()
        self._move_action(self._franka_state.tcp_pose)
        self._franka_state = self._read_robot()

        reset_pose = copy.deepcopy(self._franka_state.tcp_pose)
        reset_pose[2] += 0.10
        self._interpolate_move(reset_pose, timeout=1)
        super().go_to_rest(joint_reset)


def create_harnessvla_franka_env(override_cfg: dict, worker_info: object, robot_info: object, env_idx: int, env_cfg: dict) -> gym.Env:
    """创建 HarnessVLA 单臂 Franka 环境。"""
    environment = HarnessVLAFrankaEnv(override_cfg=override_cfg, worker_info=worker_info, robot_info=robot_info, env_idx=env_idx)
    return build_stack(environment, env_cfg)


def register_harnessvla_franka_env() -> None:
    """向 Gymnasium 注册 HarnessVLA Franka 环境。"""
    if "HarnessVLAFrankaEnv-v1" not in gym.registry:
        register(
            id="HarnessVLAFrankaEnv-v1", entry_point=("environments.real_world.franka.robot_observations.arm_camera_observations:create_harnessvla_franka_env")
        )
