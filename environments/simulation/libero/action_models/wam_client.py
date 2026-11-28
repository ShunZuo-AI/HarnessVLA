# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，将物理观测适配为 WAM 请求，并将预测适配为原生控制动作。"""

from __future__ import annotations
from functools import cached_property
from typing import Any
import numpy as np
from environments.simulation.libero.planner_tools.robot_action_format import libero_osc
from environments.simulation.libero.robot_observations.read_robot_observation import physical_observation
from harnessvla.robots.components.am_client_base import BaseWAMClient
from harnessvla.robots.components.am_contracts import AMControlSpec, WAMPrediction, WAMRequest
from harnessvla.utils.rpc import RpcClient

ACTION_SPACE = libero_osc["action_space"]


def libero_request(raw_obs: dict[str, Any]) -> WAMRequest:
    """向独立于模型的观测添加 WAM 执行契约。"""
    return {**physical_observation(raw_obs), "embodiment": libero_osc["embodiment"], "action_space": ACTION_SPACE}


class LiberoWAMClient:
    """将原始 LIBERO 观测适配为通用 WAM 输入。"""

    def __init__(self, client: RpcClient) -> None:
        self.wam = BaseWAMClient(client)

    def validate_libero(self) -> None:
        """控制循环启动前拒绝不兼容的控制器。"""
        self.controller

    @cached_property
    def controller(self) -> AMControlSpec:
        """连接模型并缓存受支持的原生控制契约。"""
        self.wam.validate_contract(libero_osc)
        return libero_osc

    def predict(self, env_obs: dict, options: dict | None = None) -> np.ndarray:
        """为现有 LIBERO 动作块执行器返回可执行动作。"""
        return self.predict_result(env_obs, options)["actions"]

    def predict_result(self, env_obs: dict, options: dict | None = None) -> WAMPrediction:
        """分别返回动作与可选预测，不混入仿真器状态。"""
        if options and options != {"mode": "eval"}:
            raise ValueError("LIBERO WAM supports only evaluation options")
        self.validate_libero()
        model_request = libero_request(env_obs)
        return self.wam.predict(model_request)

    def reset(self) -> None:
        """新回合开始时清空模型历史。"""
        self.wam.reset()

    def close(self) -> None:
        """释放模型会话资源。"""
        self.wam.close()
