# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将机器人原生物理观测编码为 UniWAM 的模型输入。"""

import numpy as np
from harnessvla.robots.components.am_contracts import WAMRequest


def encode_robotwin(request: WAMRequest) -> dict:
    """保留原始图像，按已执行目标重建策略历史。"""
    return {
        "observation": {
            native_camera_name: {"rgb": request["images"][camera_role]}
            for native_camera_name, camera_role in (("head_camera", "head"), ("left_camera", "left_wrist"), ("right_camera", "right_wrist"))
        },
        "joint_action": {"vector": request["state"]["joint_targets"]},
        "instruction": request["instruction"],
        "history": np.asarray(request["joint_target_history"], dtype=np.float32),
    }
