# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 fake_single_arm_primitives、fake_rlinf_realworld_modules 等夹具。"""

from __future__ import annotations
import sys
import types
from dataclasses import make_dataclass
from typing import Any
import pytest
from harnessvla.tools import Tool, ToolResult


class FakeSingleArmPrimitives:
    """提供 LIBERO 和 RoboCasa 共用的无运行时原语接口。"""

    instances: list[FakeSingleArmPrimitives] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.reset_calls = 0
        self.recording_started = False
        type(self).instances.append(self)

    def reset(self) -> dict[str, Any]:
        self.reset_calls += 1
        return {"success": True}

    def reset_episode(self, reason: str) -> dict[str, Any]:
        return {"success": True, "reason": reason}

    def start_recording(self) -> None:
        self.recording_started = True

    def recorded_frame_count(self) -> int:
        return 0

    def frame_slice(self, start: int) -> list[Any]:
        del start
        return []

    def stop_recording(self) -> list[Any]:
        return []

    def dump_success_criteria(self) -> str:
        return "offline success criteria"

    def segment(self, **kwargs: Any) -> dict[str, Any]:
        return {"segment": kwargs}

    @classmethod
    def for_robot(cls, primitives_type):
        """保留真实工具声明，仅替换物理执行。"""

        def operation(name):
            def handler(self, **kwargs):
                if name == "reset":
                    self.reset_calls += 1
                    return ToolResult(data={"success": True})
                return ToolResult(data={"operation": name, "arguments": kwargs})

            return handler

        declarations = {
            name: definition.with_handler(operation(definition.name)) for name, definition in vars(primitives_type).items() if isinstance(definition, Tool)
        }
        return type("Fake" + primitives_type.__name__, (cls,), {**declarations, "instances": []})


class FakeRealSenseCamera:
    """替代真实 RealSense 类，不访问硬件。"""


@pytest.fixture
def fake_single_arm_primitives() -> type[FakeSingleArmPrimitives]:
    FakeSingleArmPrimitives.instances.clear()
    return FakeSingleArmPrimitives


def fake_module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.fixture
def fake_rlinf_realworld_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """提供配置测试所需的最小 RLinf 模块，避免硬件导入副作用。"""

    franka_robot_fields = [
        "enable_camera_player",
        "enable_camera_depth",
        "max_num_steps",
        "reward_threshold",
        "action_scale",
        "enable_gripper_penalty",
        "compliance_param",
        "task_description",
        "camera_names",
        "target_ee_pose",
        "reset_ee_pose",
        "ee_pose_limit_min",
        "ee_pose_limit_max",
    ]
    franka_hardware_fields = ["robot_ip", "backend", "realtime_config", "camera_serials", "camera_type", "gripper_type", "gripper_connection", "node_rank"]
    dual_robot_fields = ["max_num_steps", "task_description", "joint_reset_qpos", "target_ee_pose", "ee_pose_limit_min", "ee_pose_limit_max"]
    dual_hardware_fields = [
        "compliance",
        "left_robot_ip",
        "right_robot_ip",
        "base_camera_serials",
        "base_camera_type",
        "left_camera_serials",
        "left_camera_type",
        "right_camera_serials",
        "right_camera_type",
        "left_gripper_type",
        "right_gripper_type",
        "left_gripper_connection",
        "right_gripper_connection",
        "realtime_config",
        "left_controller_node_rank",
        "right_controller_node_rank",
        "node_rank",
    ]

    def dataclass_for(name: str, fields: list[str]) -> type:
        return make_dataclass(name, [(field, object, None) for field in fields])

    class FakeFrankaEnv:
        pass

    fake_modules = {
        "rlinf": fake_module("rlinf", __path__=[]),
        "rlinf.envs": fake_module("rlinf.envs", __path__=[]),
        "rlinf.envs.real": fake_module("rlinf.envs.real", __path__=[]),
        "rlinf.envs.real.wrappers": fake_module("rlinf.envs.real.wrappers", build_stack=lambda env, _env_cfg: env),
        "rlinf.envs.real.franka": fake_module("rlinf.envs.real.franka", __path__=[]),
        "rlinf.envs.real.franka.base": fake_module(
            "rlinf.envs.real.franka.base", FrankaEnv=FakeFrankaEnv, FrankaEnvConfig=dataclass_for("FrankaEnvConfig", franka_robot_fields)
        ),
        "rlinf.envs.real.franka.dual_franka_tcp": fake_module(
            "rlinf.envs.real.franka.dual_franka_tcp", DualFrankaTCPEnvConfig=dataclass_for("DualFrankaTCPEnvConfig", dual_robot_fields)
        ),
        "rlinf.robotics": fake_module("rlinf.robotics", __path__=[]),
        "rlinf.robotics.parts": fake_module("rlinf.robotics.parts", __path__=[]),
        "rlinf.robotics.parts.cameras": fake_module("rlinf.robotics.parts.cameras", CameraInfo=object, RealSenseCamera=FakeRealSenseCamera),
        "rlinf.robotics.robots": fake_module("rlinf.robotics.robots", __path__=[]),
        "rlinf.robotics.robots.franka": fake_module("rlinf.robotics.robots.franka", FrankaConfig=dataclass_for("FrankaConfig", franka_hardware_fields)),
        "rlinf.robotics.robots.dual_franka": fake_module(
            "rlinf.robotics.robots.dual_franka", DualFrankaConfig=dataclass_for("DualFrankaConfig", dual_hardware_fields)
        ),
    }
    for name, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
