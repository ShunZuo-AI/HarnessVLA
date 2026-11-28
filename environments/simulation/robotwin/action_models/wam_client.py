# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，将物理观测适配为 WAM 请求，并将预测适配为原生控制动作。"""

from functools import cached_property
from typing import Any
import numpy as np
from environments.simulation.robotwin.planner_tools.robot_action_format import qpos_history_capacity, robotwin_controllers, robotwin_qpos
from environments.simulation.robotwin.robot_observations.read_robot_observation import physical_observation
from harnessvla.robots.components.am_client_base import BaseWAMClient
from harnessvla.robots.components.am_contracts import AMControlSpec, WAMPrediction, WAMRequest
from harnessvla.utils.rpc import RpcClient


def robotwin_request(observation: dict[str, Any], controller: AMControlSpec = robotwin_qpos, *, history_length: int = 0) -> WAMRequest:
    """向 RoboTwin 原生观测添加选定执行契约。"""
    joint_target_history = {}
    if history_length:
        if "qpos_history" not in observation:
            raise ValueError("The selected WAM requires qpos_history from executed controller targets")
        joint_target_history["joint_target_history"] = observation["qpos_history"][-history_length:]
    return {**joint_target_history, **physical_observation(observation), "embodiment": controller["embodiment"], "action_space": controller["action_space"]}


class RoboTwinWAMClient:
    """返回符合原生执行器要求的关节或末端动作块。"""

    @cached_property
    def controller(self) -> AMControlSpec:
        caps = self.wam.model_meta
        try:
            controller = robotwin_controllers[caps["control"]["action_space"]]
        except KeyError:
            raise ValueError(f"Unsupported RoboTwin action space: {caps['control']['action_space']}") from None
        self.wam.validate_contract(controller)
        shape = caps.get("joint_target_history_shape")
        if shape and (not 1 <= shape[0] <= qpos_history_capacity or shape[1] != 14):
            raise ValueError(f"Unsupported RoboTwin joint_target_history_shape: {shape}")
        return controller

    @property
    def action_type(self) -> str:
        return self.controller["action_type"]

    @property
    def history_length(self) -> int:
        """返回模型所需历史窗口长度，无需历史时返回零。"""
        shape = self.wam.model_meta.get("joint_target_history_shape")
        return shape[0] if shape else 0

    def __init__(self, client: RpcClient) -> None:
        self.wam = BaseWAMClient(client)

    def validate_robotwin(self) -> None:
        """执行动作前拒绝不兼容的模型控制器。"""
        self.controller

    def predict(self, observation: dict[str, Any]) -> np.ndarray:
        """返回所选平台控制格式下的可执行动作。"""
        return self.predict_result(observation)["actions"]

    def predict_result(self, observation: dict[str, Any]) -> WAMPrediction:
        """返回经校验的动作块及模型元数据。"""
        return self.wam.predict(robotwin_request(observation, self.controller, history_length=self.history_length))

    def reset(self) -> None:
        """新回合前清空模型历史。"""
        self.wam.reset()

    def close(self) -> None:
        """释放 RPC 客户端及会话资源。"""
        self.wam.close()
