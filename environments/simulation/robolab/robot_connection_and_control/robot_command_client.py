# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robolab 接入，通过 RPC 连接环境服务，转发观测、重置和动作请求。"""

from __future__ import annotations
from typing import Any
from harnessvla.environment_runtime.env_client_base import BaseEnvClient


class RoboLabEnvClient(BaseEnvClient):
    """使用公共环境路由并公开原生回合状态。"""

    rpc_timeouts_s = {**BaseEnvClient.rpc_timeouts_s, "env.reset": 300.0, "env.step": 120.0, "env.chunk_step": 600.0}

    def __init__(self, client: Any, *, expected_meta: dict[str, Any]) -> None:
        self.terminated = False
        self.truncated = False
        self.last_info: dict[str, Any] = {}
        super().__init__(client, expected_meta=expected_meta)

    def reset(self) -> dict[str, Any]:
        self.terminated = False
        self.truncated = False
        self.last_info = {}
        return super().reset()

    def step(self, flat_action: Any) -> tuple:
        if self.terminated or self.truncated:
            raise RuntimeError("RoboLab episode has ended")
        result = super().step(flat_action)
        self.terminated = bool(result[2])
        self.truncated = bool(result[3])
        self.last_info = dict(result[4])
        return result

    def chunk_step(self, flat_actions: Any, *, return_all_frames: bool = False) -> tuple:
        if self.terminated or self.truncated:
            raise RuntimeError("RoboLab episode has ended")
        step_response = super().chunk_step(flat_actions, return_all_frames=return_all_frames)
        self.terminated = bool(step_response[2])
        self.truncated = bool(step_response[3])
        self.last_info = dict(step_response[4])
        return step_response

    def get_status(self) -> dict[str, Any]:
        return self._client.call("env.get_status", timeout_s=self.rpc_timeouts_s["default"])
