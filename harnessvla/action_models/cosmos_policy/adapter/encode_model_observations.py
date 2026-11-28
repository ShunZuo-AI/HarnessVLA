# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将机器人原生物理观测编码为 Cosmos Policy 的模型输入。"""

from typing import Any
import numpy as np

STATE_SCHEMA = {"gripper_qpos": 2, "eef_position": 3, "eef_quaternion_xyzw": 4}


def encode_libero(request: dict[str, Any]) -> dict[str, Any]:
    """编码官方双路 256 像素图像和夹爪、位置、四元数状态。"""
    observation = {}
    for source, target in (("primary", "primary_image"), ("wrist", "wrist_image")):
        camera_image = request["images"][source]
        if camera_image.shape != (256, 256, 3):
            raise ValueError(f"{source} must be an RGB image shaped [256, 256, 3]")
        observation[target] = np.ascontiguousarray(camera_image)
    observation["proprio"] = np.concatenate([request["state"][name] for name in STATE_SCHEMA])
    return {"observation": observation, "instruction": request["instruction"]}
