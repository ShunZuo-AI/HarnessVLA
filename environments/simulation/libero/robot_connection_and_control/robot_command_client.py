# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，通过 RPC 连接环境服务，转发观测、重置和动作请求。"""

from __future__ import annotations
from typing import Any
import numpy as np
from harnessvla.environment_runtime.env_client_base import BaseEnvClient
from harnessvla.utils.rpc import RpcClient


class LiberoEnvClient(BaseEnvClient):
    """通过 RPC 控制 LIBERO 环境并跟踪回合状态。"""

    rpc_timeouts_s = {**BaseEnvClient.rpc_timeouts_s, "env.render_camera": 120.0}

    def __init__(self, client: RpcClient, *, expected_meta: dict, return_all_frames: bool = False):
        self.return_all_frames = return_all_frames
        self.terminated = False
        self.truncated = False
        super().__init__(client, expected_meta=expected_meta)

    def update_episode_status(self, terminated_flags: Any, truncated_flags: Any) -> None:
        """记录环境返回的回合结束状态。"""
        self.terminated |= bool(np.asarray(terminated_flags).any())
        self.truncated |= bool(np.asarray(truncated_flags).any())

    def reset(self) -> tuple[dict, Any]:
        """重置环境并清除回合结束状态。"""
        self.last_obs, reset_info = super().reset()
        self.terminated = False
        self.truncated = False
        return self.last_obs, reset_info

    def step(self, action) -> tuple[dict, Any, np.ndarray, Any, Any]:
        """执行单步动作并更新回合状态。"""
        assert not (self.terminated or self.truncated), "env.step called after the episode signaled term/trunc"
        step_result = super().step(action)
        _, _, terminated_flags, truncated_flags, _ = step_result
        self.update_episode_status(terminated_flags, truncated_flags)
        return step_result

    def chunk_step(self, actions, *, return_all_frames: bool | None = None) -> tuple[Any, Any, Any, Any, Any]:
        """批量执行动作并更新回合状态，可选择返回每步观测或最终观测。"""
        assert not (self.terminated or self.truncated), "env.chunk_step called after the episode signaled term/trunc"
        if return_all_frames is None:
            return_all_frames = self.return_all_frames
        chunk_result = super().chunk_step(actions, return_all_frames=return_all_frames)
        _, _, terminated_flags, truncated_flags, _ = chunk_result
        self.update_episode_status(terminated_flags, truncated_flags)
        return chunk_result

    def raw_obs(self) -> dict:
        return self._client.call("env.raw_obs", timeout_s=self.rpc_timeouts_s["default"])

    def render_camera(self, camera_name: str = "agentview", height: int = 1024, width: int = 1024, depth: bool = False):
        return super().render_camera(camera_name, height=height, width=width, depth=depth)

    def get_camera_meta(self, camera_name: str = "agentview", height: int = 256, width: int = 256) -> dict | None:
        return super().get_camera_meta(camera_name, height=height, width=width)
