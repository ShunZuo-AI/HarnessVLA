# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""限定可向规划器公开的观测与动作预算字段，并校验 RGB 数据。"""

import numpy as np

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
arx_x5_joint_fields = {"left_arm_joint_state": 6, "left_ee_joint_state": 1, "right_arm_joint_state": 6, "right_ee_joint_state": 1}
state_keys = tuple(f"{arm}_{field}" for arm in ("left", "right") for field in ("ee_pose", "ee_joint_state", "arm_joint_state"))
CAMERA_KEYS = ("color", "depth", "distance_to_image_plane", "intrinsic_matrix", "extrinsic_matrix", "shape")


def public_episode_budget(status: dict) -> dict[str, int]:
    """提取原生动作计数，不暴露得分或诊断。"""
    step = int(status["step"])
    step_limit = int(status["step_limit"])
    return {"step": step, "step_limit": step_limit, "remaining_steps": max(0, step_limit - step)}


def public_observation(obs: dict) -> dict:
    """仅保留 RGB-D、标定、本体状态和公开指令。"""
    return {
        "instruction": obs.get("instruction", ""),
        "state": {key: obs["state"][key] for key in state_keys if key in obs.get("state", {})},
        "vision": {name: {key: camera[key] for key in CAMERA_KEYS if key in camera} for name, camera in obs.get("vision", {}).items() if name in CAMERAS},
    }


def validate_rgb(obs: dict) -> None:
    """校验头部与腕部图像为非空 HWC uint8 数据。"""

    for name in CAMERAS:
        rgb = np.asarray(obs.get("vision", {}).get(name, {}).get("color"))
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) == 0 or rgb.dtype != np.uint8:
            raise ValueError(f"RoboDojo observation requires HWC uint8 RGB: {name}")
