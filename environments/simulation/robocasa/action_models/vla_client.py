# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过 RPC 访问 RoboCasa 的 RLDX 动作模型。"""

from __future__ import annotations
from harnessvla.robots.components.am_client_base import BaseVLAClient


class RoboCasaVLAClient(BaseVLAClient):
    """访问 RoboCasa VLA，使用客户端私有会话标识。"""

    def get_modality_config(self) -> dict:
        return self._client.call("vla.get_modality_config", timeout_s=self.rpc_timeouts_s["default"])

    def predict(self, obs_dict: dict, options: dict) -> dict:
        """执行推理并返回原始动作映射。"""
        return super().predict(obs_dict, options)

    def reset_session(self) -> dict:
        """重置当前客户端会话的 RLDX 记忆和 RTC。"""
        return self._client.call("vla.reset_session", timeout_s=self.rpc_timeouts_s["default"])
