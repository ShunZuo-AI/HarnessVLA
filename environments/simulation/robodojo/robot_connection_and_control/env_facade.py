# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 RoboDojo 观测、动作、重置、运动规划等能力注册成主线程 RPC 接口。"""

from __future__ import annotations
from typing import Any
from harnessvla.environment_runtime.env_facade_base import BaseEnvFacade
from harnessvla.utils.rpc.main_thread_serve import MainThreadServeMixin


class RoboDojoEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """保留现有 RoboDojo RPC 方法和传输数据结构。"""

    def __init__(self, env) -> None:
        self.env = env
        self.eval_fair = env.eval_fair
        super().__init__()

    def register_rpc_methods(self) -> None:
        super().register_rpc_methods()
        self._rpc.update({
            "env.get_obs": self.get_obs,
            "env.get_status": self.get_status,
            "env.get_reward_details": self.get_reward_details,
            "env.get_safety_status": self.get_safety_status,
            "env.solve_ik_position": self.solve_ik_position,
            "env.get_motion_state": self.get_motion_state,
            "env.plan_arm_path": self.plan_arm_path,
            "env.step_joint_update": self.step_joint_update,
            "env.is_success": self.is_success,
            "env.get_score": self.get_score,
            "env.close": self.request_close,
        })
        self._readonly_methods.update([
            "env.get_env_meta",
            "env.get_task_language",
            "env.get_camera_meta",
            "env.render_camera",
            "env.get_obs",
            "env.get_status",
            "env.get_reward_details",
            "env.get_score",
            "env.get_safety_status",
            "env.solve_ik_position",
            "env.get_motion_state",
            "env.plan_arm_path",
        ])
        if self.eval_fair:
            # Restrict RPC visibility for replay clients, independently of
            # planner tool registration (which never exposes diagnostics).
            for method_name in ("env.get_reward_details", "env.get_safety_status", "env.is_success", "env.get_score", "env.reset"):
                self._rpc.pop(method_name, None)

    def get_env_meta(self) -> dict:
        return self.env.get_env_meta()

    def get_task_language(self) -> str:
        return self.env.get_task_language()

    def get_camera_meta(self, camera_name: str, height=None, width=None) -> dict:
        return self.env.get_camera_meta(camera_name, height, width)

    def render_camera(self, camera_name: str, height=None, width=None, depth=False) -> Any:
        return self.env.render_camera(camera_name, height, width, depth)

    def reset(self) -> dict:
        return self.env.reset_episode()

    def step(self, flat_action, *, expected_step=None, capture: bool = False):
        return self.env.step_native(flat_action, expected_step=expected_step, capture=capture)

    def chunk_step(self, flat_actions, *, return_all_frames: bool = False):
        raise NotImplementedError("RoboDojo uses step for action control")

    def get_obs(self) -> dict:
        return self.env.get_obs()

    def get_status(self) -> dict:
        return self.env.get_status()

    def get_reward_details(self) -> dict:
        return self.env.get_reward_details()

    def get_safety_status(self) -> dict:
        return self.env.get_safety_status()

    def solve_ik_position(self, arm: str, xyz: list) -> dict:
        return self.env.solve_ik_position(arm, xyz)

    def get_motion_state(self) -> dict:
        return self.env.get_motion_state()

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict:
        return self.env.plan_arm_path(arm, target_pose)

    def step_joint_update(
        self, arm: str, arm_qpos: list[float] | None = None, gripper: float | None = None, *, expected_step: int | None = None, capture: bool = False
    ) -> dict:
        return self.env.step_joint_update(arm, arm_qpos, gripper, expected_step=expected_step, capture=capture)

    def is_success(self) -> bool:
        return self.env.is_success()

    def get_score(self) -> float:
        """读取原生得分，不推进环境。"""
        return self.env.get_score()

    def request_close(self) -> None:
        self._shutdown_event.set()

    def close(self) -> None:
        self.env.close()
