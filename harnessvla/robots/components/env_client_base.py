# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""环境客户端基类，提供观测、重置、动作等统一 RPC 调用接口。"""

from __future__ import annotations
from functools import cached_property
from typing import Any
import numpy as np
from harnessvla.robots.components.action_spec import validate_action


class BaseEnvClient:
    """通过统一 RPC 接口访问机器人环境。"""

    rpc_timeouts_s: dict[str, float] = {"default": 30.0, "env.reset": 120.0, "env.step": 60.0, "env.chunk_step": 120.0, "env.render_camera": 120.0}

    def __init__(self, client, *, expected_meta: dict, reset_on_connect: bool = True):
        self._client = client
        server_meta = self._client.call("env.get_env_meta", timeout_s=self.rpc_timeouts_s["default"])
        assert server_meta == expected_meta, (
            f"env_meta mismatch: expected={expected_meta!r} actual={server_meta!r}. "
            "The env_server was launched with different args than this client "
            "expects — kill the stale env_server and relaunch."
        )
        if reset_on_connect:
            self.reset()

    @cached_property
    def action_specs(self) -> dict[str, dict[str, Any]]:
        """首次使用直接动作时读取原生动作布局。"""
        return self._client.call("env.get_action_spec", timeout_s=self.rpc_timeouts_s["default"])

    def validate_action(self, values: list[float], action_type: str | None = None) -> np.ndarray:
        """发送动作前校验直接控制参数。"""
        if action_type is None:
            action_type = next(iter(self.action_specs))
        if action_type not in self.action_specs:
            raise ValueError(f"unsupported environment action type: {action_type!r}")
        return validate_action(values, self.action_specs[action_type])

    def reset(self):
        """重置环境并缓存初始观测。"""
        self.last_obs = self._client.call("env.reset", timeout_s=self.rpc_timeouts_s["env.reset"])
        return self.last_obs

    def step(self, flat_action, *, capture: bool = False):
        """执行单步动作并返回环境结果。"""
        result = self._client.call("env.step", args=(flat_action,), kwargs={"capture": True} if capture else None, timeout_s=self.rpc_timeouts_s["env.step"])
        self.last_obs = (result["result"] if capture else result)[0]
        return result

    def chunk_step(self, flat_actions, *, return_all_frames: bool = False):
        """批量执行动作，可返回逐步观测或最终观测。"""
        rpc_response = self._client.call(
            "env.chunk_step", args=(flat_actions,), kwargs={"return_all_frames": return_all_frames}, timeout_s=self.rpc_timeouts_s["env.chunk_step"]
        )
        observation_field = rpc_response[0]
        if isinstance(observation_field, list):
            self.last_obs = observation_field[-1]
        else:
            self.last_obs = observation_field
        return rpc_response

    def get_camera_meta(self, camera_name, **kwargs):
        return self._client.call("env.get_camera_meta", kwargs={"camera_name": camera_name, **kwargs}, timeout_s=self.rpc_timeouts_s["default"])

    def render_camera(self, camera_name, **kwargs):
        return self._client.call("env.render_camera", kwargs={"camera_name": camera_name, **kwargs}, timeout_s=self.rpc_timeouts_s["env.render_camera"])

    def get_task_language(self) -> str | None:
        """返回当前任务的语言描述。"""
        return self._client.call("env.get_task_language", timeout_s=self.rpc_timeouts_s["default"])
