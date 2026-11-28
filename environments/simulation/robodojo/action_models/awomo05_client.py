# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""向 Awomo05 发送每步观测和关节状态，获取 8 步原生动作并维护策略会话。"""

from __future__ import annotations
from typing import Any
import numpy as np
from environments.simulation.robodojo.robot_connection_and_control.read_environment_state import CAMERAS, arx_x5_joint_fields
from harnessvla.robots.components.am_client_base import BaseVLAClient

REPLAN_STEPS = 8


class Awomo05Client(BaseVLAClient):
    """发送逐步观测并接收原生关节动作。"""

    def update_obs(self, obs: dict[str, Any], step: int) -> None:
        """发送图像、关节状态和任务指令。"""
        payload = {
            "instruction": obs["instruction"],
            "state": {key: obs["state"][key] for key in arx_x5_joint_fields},
            "vision": {name: {"color": obs["vision"][name]["color"]} for name in CAMERAS},
        }
        self._client.call("vla.update_obs", args=(payload, step), timeout_s=self.rpc_timeouts_s["predict"])

    def get_action(self) -> list[dict[str, Any]]:
        """校验原生关节动作块。"""
        joint_targets = self._client.call("vla.get_action", timeout_s=self.rpc_timeouts_s["predict"])
        if not isinstance(joint_targets, (list, tuple)) or len(joint_targets) != REPLAN_STEPS:
            raise ValueError(f"Awomo05 must return {REPLAN_STEPS} native joint actions")
        for joint_target in joint_targets:
            if not isinstance(joint_target, dict):
                raise ValueError("Awomo05 requires native joint action dictionaries")
            if set(joint_target) != set(arx_x5_joint_fields):
                raise ValueError("Awomo05 returned unexpected action fields")
            for key, size in arx_x5_joint_fields.items():
                value = np.asarray(joint_target[key])
                if value.shape != (size,) or not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
                    raise ValueError(f"Awomo05 {key} must contain {size} finite values")
        return joint_targets

    def reset_session(self) -> None:
        """获取模型使用权并重置原生回合历史。"""
        self._client.call("vla.reset_session", timeout_s=self.rpc_timeouts_s["predict"])

    def end_episode(self) -> None:
        """释放模型使用权，保留可复用运行连接。"""
        self._client.call("vla.end_episode")

    def close(self) -> None:
        """关闭当前客户端 RPC 会话。"""
        self._client.close()
