# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，整理模型无关的物理观测、相机图像和机器人状态。"""

from typing import Any
import numpy as np
from harnessvla.robots.components.am_contracts import AMObservation

robotwin_cameras = ("head", "left_wrist", "right_wrist")


def physical_observation(observation: dict[str, Any]) -> AMObservation:
    """保留原生图像方向和关节动作向量。"""
    native = observation["robot_state"]
    state_fields = {
        "qpos_target14": "joint_targets",
        "arm_qpos_real12": "joint_positions",
        "left_eef_pose": "left_eef_pose",
        "right_eef_pose": "right_eef_pose",
        "left_tcp_pose": "left_tcp_pose",
        "right_tcp_pose": "right_tcp_pose",
        "left_gripper": "left_gripper",
        "right_gripper": "right_gripper",
    }
    return {
        "images": {name: view["rgb"] for name, view in observation["views"].items()},
        "state": {target: np.atleast_1d(native[source]) for source, target in state_fields.items() if source in native},
        "instruction": observation["task_language"],
    }
