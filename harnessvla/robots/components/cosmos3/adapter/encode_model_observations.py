# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将机器人原生物理观测编码为 Cosmos3 的模型输入。"""

from typing import Any
import numpy as np


def encode_libero(request: dict, *, policy: Any) -> dict:
    """使用 RLinf 组装图像和原生动作请求。"""
    # Physical views are vertically flipped; RLinf expects a 180-degree rotation.
    observation = {
        "main_images": np.ascontiguousarray(request["images"]["primary"][:, ::-1])[None],
        "wrist_images": np.ascontiguousarray(request["images"]["wrist"][:, ::-1])[None],
        "task_descriptions": [request["instruction"]],
    }
    payload, robot_state = policy.build_request(observation, mode="eval")
    return {"payload": payload, "state": robot_state}
