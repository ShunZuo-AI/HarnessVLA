# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""在 RLinf RoboDojo 环境上增加 Agent 所需观测、原生动作转换、解析式控制和执行回执。"""

from __future__ import annotations
import threading
from copy import deepcopy
from typing import Any
import numpy as np
import torch
from environments.simulation.robodojo.robot_connection_and_control.agent_support import (
    SafetyMonitor,
    VideoRecorder,
    _motion_state,
    _obs_dict,
    _plan_arm_path,
    _reward_details,
    _solve_ik_position,
    _status,
    arm_target,
    gripper_value,
    motion_robot,
)
from harnessvla.robot_runtime import RoboDojoEnv
from harnessvla.utils.run_logging import get_logger

logger = get_logger(__name__)


def infer_action_type(action: dict) -> str:
    return "ee" if any(key.endswith("_ee_pose") for key in action) else "joint"


def _policy_action(action: Any) -> dict:
    """将 ARX-X5 策略向量转换为四组原生关节字段。"""
    if isinstance(action, dict):
        return action
    array = np.asarray(action, dtype=np.float64)
    if array.shape != (14,) or not np.isfinite(array).all():
        raise ValueError("RoboDojo policy action must have shape (14,) and finite values")
    return dict(zip(("left_arm_joint_state", "right_arm_joint_state", "left_ee_joint_state", "right_ee_joint_state"), np.split(array, [6, 12, 13])))


class RoboDojoAgentEnv(RoboDojoEnv):
    """为单场景代理提供原生观测和诊断适配。"""

    def __init__(self, cfg, *, meta: dict, video_dir: str = "") -> None:
        self.meta = meta
        self.eval_fair = meta.get("mode", "dev") == "eval-fair"
        self.recorder = VideoRecorder(video_dir)
        self.bottle_mon = SafetyMonitor(self.meta.get("task", ""))
        super().__init__(cfg, 1, 0, 1, None, record_metrics=False)
        try:
            seed_manager = self.env.seed_manager
            seed_manager.config["seed"] = meta.get("seed", 0)
            seed_manager.init_eval()
            self.venv.reset(env_seeds=[meta["layout"]])
        except BaseException:
            self.close()
            raise

    def update_reset_state_ids(self, env_idx=None) -> None:
        """按请求的官方布局标识启动代理回合。"""
        self.reset_state_ids = torch.tensor([self.meta["layout"]], dtype=torch.long)

    def _sub_env(self, env_id: int = 0) -> Any:
        """返回单环境运行槽位。"""
        if env_id != 0:
            raise IndexError(f"invalid RoboDojo env_id: {env_id}")
        return self.venv.envs[env_id]

    @property
    def env(self) -> Any:
        return self._sub_env().env

    def get_native_obs(self, *, capture: bool = True) -> dict:
        """读取原生观测，可记录彩色图像。"""
        return _obs_dict(self.env, self.recorder if capture else None)

    def reset(self, env_idx=None, env_seeds=None):
        """通过 RLinf 重置环境并初始化回合诊断。"""
        result = super().reset(env_idx=env_idx, env_seeds=env_seeds)
        self.bottle_mon = SafetyMonitor(self.meta.get("task", ""))
        return result

    def _observation(self, *, capture: bool = True) -> dict:
        observation = self.get_native_obs(capture=capture)
        if self.eval_fair:
            from environments.simulation.robodojo.robot_connection_and_control.read_environment_state import public_observation

            return public_observation(observation)
        return observation

    def get_env_meta(self) -> dict[str, Any]:
        """返回服务启动时的元数据。"""
        return dict(self.meta)

    def get_task_language(self) -> str:
        from environments.simulation.robodojo.robot_tasks.robot_task_definitions import resolve_instruction

        return resolve_instruction(self.env)

    def get_camera_meta(self, camera_name: str, height: int | None = None, width: int | None = None) -> dict[str, Any]:
        camera = (self.env.get_obs(env_idx=0).get("vision") or {}).get(camera_name)
        if camera is None:
            raise ValueError(f"unknown camera: {camera_name!r}")
        metadata: dict[str, Any] = {
            "camera_name": camera_name,
            "intrinsic_matrix": camera.get("intrinsic_matrix"),
            "extrinsic_matrix": camera.get("extrinsic_matrix"),
        }
        color = camera.get("color")
        if color is not None:
            shape = np.asarray(color).shape
            metadata["height"], metadata["width"] = int(shape[0]), int(shape[1])
        return metadata

    def render_camera(self, camera_name: str, height: int | None = None, width: int | None = None, depth: bool = False) -> Any:
        del height, width  # Isaac Sim cameras render at a fixed resolution
        camera = (self.env.get_obs(env_idx=0).get("vision") or {}).get(camera_name)
        if camera is None:
            raise ValueError(f"unknown camera: {camera_name!r}")
        rgb = np.asarray(camera.get("color"))
        if not depth:
            return rgb
        depth_map = camera.get("distance_to_image_plane")
        if depth_map is None:
            depth_map = camera.get("depth")
        return rgb, (np.asarray(depth_map) if depth_map is not None else None)

    def reset_episode(self) -> dict[str, Any]:
        if self.eval_fair:
            raise RuntimeError("eval-fair does not allow episode reset")
        self.venv.reset(env_seeds=[self.meta["layout"]])
        self.bottle_mon = SafetyMonitor(self.meta.get("task", ""))
        return self.get_native_obs()

    def get_motion_state(self) -> dict[str, Any]:
        """返回实测位姿、夹爪开度和保持中的控制目标。"""
        return _motion_state(self.env)

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        return _plan_arm_path(self.env, arm, target_pose)

    def step_joint_update(
        self, arm: str, arm_qpos: list[float] | None = None, gripper: float | None = None, *, expected_step: int | None = None, capture: bool = False
    ) -> dict[str, Any]:
        """执行路径点，保留所有未指定目标。"""
        try:
            robot = motion_robot(self.env, arm)
            if arm_qpos is None and gripper is None:
                raise ValueError("set arm_qpos and/or gripper")
            if arm_qpos is not None:
                arm_qpos = arm_target(self.env, robot, arm_qpos)
            if gripper is not None:
                gripper = gripper_value(gripper)
        except (ValueError, TypeError) as exception:
            if expected_step is None:
                raise
            return self._action_receipt(self._rejected(str(exception), capture=capture))
        info = self._receipt(int(self.env.take_action_cnt[0]))
        if info["terminated"] or info["truncated"]:
            return self._action_receipt(self._stopped_step(info, capture=capture))
        action = self.get_motion_state()["targets"]
        if arm_qpos is not None:
            action[f"{arm}_arm_joint_state"] = arm_qpos
        if gripper is not None:
            action[f"{arm}_ee_joint_state"] = [gripper]
        return self._action_receipt(self.step_native(action, expected_step=expected_step, capture=capture))

    def step_native(self, flat_action, *, expected_step: int | None = None, capture: bool = False):
        """校验预期步数后执行原生动作并返回权威计数。"""
        try:
            flat_action = _policy_action(flat_action)
            action_type = infer_action_type(flat_action)
        except (ValueError, TypeError, KeyError) as exception:
            if expected_step is None:
                raise
            return self._rejected(str(exception), capture=capture)
        before = int(self.env.take_action_cnt[0])
        if expected_step is not None and (type(expected_step) is not int or expected_step != before):
            return self._rejected("native action counter differs from expected_step", capture=capture)
        info = self._receipt(before)
        if info["terminated"] or info["truncated"]:
            if self.eval_fair and expected_step is None and before >= info["status"]["step_limit"]:
                raise RuntimeError("Episode step budget exhausted")
            return self._stopped_step(info, capture=capture)
        if capture:
            # Flush the previous camera frame before reading each captured observation.
            self.env.get_obs(env_idx=0)
            before_observation = deepcopy(self._observation(capture=False))
        self._sub_env(0).apply_action(flat_action, action_type, eval_fair=self.eval_fair)
        if capture:
            self.env.get_obs(env_idx=0)
        if self.eval_fair:
            result = self._observation(), 0.0, False, self._receipt(before)
        else:
            alarms = self.bottle_mon.check(self.env)
            if alarms:
                logger.warning("SAFETY ALARM: %s", alarms)
            observation = self.get_native_obs()
            reward_details = _reward_details(self.env, self.bottle_mon)
            reward = float(reward_details.get("reward", 0.0) or 0.0)
            info = self._receipt(before)
            info.update(step_limit=int(self.env.step_lim), safety=alarms)
            result = observation, reward, info["terminated"], info
        if capture:
            return {"result": result, "before_observation": before_observation, "action": flat_action, "action_type": action_type}
        return result

    def get_obs(self) -> dict[str, Any]:
        return self._observation()

    def get_status(self) -> dict[str, Any]:
        if self.eval_fair:
            return {"step": int(self.env.take_action_cnt[0]), "step_limit": int(self.env.step_lim)}
        return _status(self.env, self.bottle_mon)

    def get_reward_details(self) -> dict[str, Any]:
        return _reward_details(self.env, self.bottle_mon)

    def solve_ik_position(self, arm: str, xyz: list) -> dict[str, Any]:
        return _solve_ik_position(self.env, arm, xyz)

    def get_safety_status(self) -> dict[str, Any]:
        return self.bottle_mon.status()

    def is_success(self) -> bool:
        return bool(self.env.is_success(env_idx=0))

    def get_score(self) -> float:
        """成功判定完成后读取缓存的原生得分。"""
        if not hasattr(self.env, "get_score"):
            return 0.0
        return float(self.env.reward_manager.get_score()[0])

    def close(self, clear_cache: bool = True) -> None:
        """释放相机和仿真应用前保存视频。"""
        if self._closed:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        logger.info("[robodojo-env] shutdown begin")
        try:
            paths = self.recorder.close()
            logger.info("[robodojo-env] videos written: %s", paths)
        finally:
            super().close(clear_cache)
            logger.info("[robodojo-env] shutdown complete")

    def _receipt(self, before, *, rejection=None):
        status = self.get_status()
        return {
            "step_before": before,
            "step_after": status["step"],
            "executed_actions": status["step"] - before,
            "status": status,
            "terminated": not self.eval_fair and bool(status.get("success")),
            "truncated": status["step"] >= status["step_limit"] or bool(self.env.end_flag[0]),
            **({"rejection": rejection} if rejection else {}),
        }

    def _rejected(self, message, *, capture):
        before = int(self.env.take_action_cnt[0])
        return self._stopped_step(self._receipt(before, rejection=message), capture=capture)

    def _stopped_step(self, info, *, capture):
        result = self._observation(), 0.0, info["terminated"], info
        return {"result": result} if capture else result

    @staticmethod
    def _action_receipt(response):
        captured = isinstance(response, dict)
        result = response["result"] if captured else response
        observation, _, _, info = result
        receipt = dict(info)
        receipt["episode_status"] = receipt.pop("status")
        if captured:
            return {**response, "result": receipt, "step_result": result}
        receipt["observation"] = observation
        return receipt
