# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 π0.5 的预测转换为 ARX-X5 原生绝对关节目标。"""

from __future__ import annotations
import numpy as np
from harnessvla.robots.components.pi05_vla_client import Pi05VLAClient

predicted_action_count = 50
executed_actions_per_chunk = 10


class RoboDojoPi05Client(Pi05VLAClient):
    """每次执行预测的前十步，下一块重新读取环境观测。"""

    def __init__(self, client):
        super().__init__(client, embodiment="robodojo")

    def infer(self, observation: dict, instruction: str) -> list[dict]:
        """先校验全部 50 个目标，再取前 10 个；关节顺序为双臂各六维、双夹爪各一维。"""
        predicted_joint_targets = np.asarray(self.predict({**observation, "instruction": instruction}), dtype=np.float32)
        if predicted_joint_targets.shape != (predicted_action_count, 14) or not np.isfinite(predicted_joint_targets).all():
            raise ValueError("Pi0.5 must return finite actions with shape (50, 14)")
        executable_targets = predicted_joint_targets[:executed_actions_per_chunk]
        return [
            {
                "left_arm_joint_state": joint_target[:6],
                "right_arm_joint_state": joint_target[6:12],
                "left_ee_joint_state": joint_target[12:13],
                "right_ee_joint_state": joint_target[13:14],
            }
            for joint_target in executable_targets
        ]
