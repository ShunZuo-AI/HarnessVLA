# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为 VPP2 提供历史观测与任务指令，校验 32×16 预测，取前 24 步末端动作。"""

from __future__ import annotations
import numpy as np
from harnessvla.robots.components.am_client_base import BaseVLAClient

ACTION_HORIZON = 32
REPLAN_STEPS = 24


class VPP2Client(BaseVLAClient):
    """发送图像历史、本体状态和代理子任务。"""

    rpc_timeouts_s = {**BaseVLAClient.rpc_timeouts_s, "predict": 600.0}

    def infer(self, observation: dict, instruction: str) -> list[dict]:
        """校验完整预测，再返回可执行前缀。"""
        predicted_targets = np.asarray(self.predict({**observation, "instruction": instruction}), dtype=np.float32)
        if predicted_targets.shape != (ACTION_HORIZON, 16) or not np.isfinite(predicted_targets).all():
            raise ValueError("VPP2 must return finite actions with shape (32, 16)")
        return [
            {
                "left_ee_pose": dual_arm_target[:7],
                "left_ee_joint_state": dual_arm_target[7:8],
                "right_ee_pose": dual_arm_target[8:15],
                "right_ee_joint_state": dual_arm_target[15:16],
            }
            for dual_arm_target in predicted_targets[:REPLAN_STEPS]
        ]
