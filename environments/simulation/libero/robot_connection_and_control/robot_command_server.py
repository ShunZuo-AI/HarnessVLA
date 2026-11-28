# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，创建并持有机器人/仿真环境，将环境操作暴露为 RPC 服务。"""

from __future__ import annotations
import argparse
import os
import sys
from typing import TYPE_CHECKING, Any
import numpy as np
from omegaconf import OmegaConf
from harnessvla.robots.components.action_spec import box_action_spec
from harnessvla.robots.components.env_facade_base import BaseEnvFacade
from harnessvla.utils.convert_arrays_to_numpy import to_numpy_tree
from harnessvla.utils.run_logging import get_logger

# MuJoCo env vars must be set BEFORE importing anything that touches MuJoCo.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
assert "mujoco" not in sys.modules, "mujoco must not be imported before MUJOCO_GL/PYOPENGL_PLATFORM are set"

logger = get_logger("libero_env_server")

os.environ.setdefault("ROBOT_PLATFORM", "LIBERO")

# torch and LiberoEnv are only imported at call time (after --cuda-device
# sets CUDA_VISIBLE_DEVICES in main()); LiberoEnv transitively imports torch.
if TYPE_CHECKING:
    import torch  # noqa: F401  (transitive dep of LiberoEnv; type-check only)
    from harnessvla.robot_runtime import LiberoEnv


# Config builders


def build_env_cfg(*, task_suite_name: str = "libero_spatial", specific_reset_id: int = 0, seed: int = 0, max_episode_steps: int = 10000) -> Any:

    config = OmegaConf.create({
        "env_type": "libero",
        "task_suite_name": task_suite_name,
        "auto_reset": False,
        "ignore_terminations": False,
        "max_steps_per_rollout_epoch": max_episode_steps,
        "max_episode_steps": max_episode_steps,
        "use_rel_reward": False,
        "use_step_penalty": False,
        "reward_coef": 1.0,
        "reset_gripper_open": True,
        "is_eval": True,
        "seed": seed,
        "group_size": 1,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "specific_reset_id": specific_reset_id,
        "video_cfg": {"save_video": True, "info_on_video": True, "video_base_dir": "/tmp/primitive_videos"},
        "init_params": {
            "camera_heights": 256,
            "camera_widths": 256,
            # Render depth too, so we can back-project pixels to world
            # from depth + camera calibration
            "camera_depths": True,
            "horizon": max_episode_steps,
            # RLinf counts policy steps after reset settling and owns truncation.
            # LIBERO replaces robosuite's done flag with task success.
            "ignore_done": True,
            **({"robots": [os.environ["LIBERO_ROBOT_BASE"]]} if os.environ.get("LIBERO_ROBOT_BASE") else {}),
        },
    })
    return config


def make_env(task_id: int, seed: int, suite_name: str = "libero_spatial", max_episode_steps: int = 10000) -> LiberoEnv:
    """按任务标识和种子创建单环境 LIBERO。"""
    from harnessvla.robot_runtime import LiberoEnv
    from harnessvla.robot_runtime import libero_benchmark as _bench_mod

    suite = _bench_mod.get_benchmark(suite_name)()
    if not 0 <= task_id < suite.n_tasks:
        raise ValueError(f"task_id must be in [0, {suite.n_tasks}) for suite {suite_name!r}; got {task_id}")
    trials = len(suite.get_task_init_states(task_id))
    if trials == 0:
        raise ValueError(f"Suite {suite_name!r}, task {task_id} has no initial states")
    first_id = sum(len(suite.get_task_init_states(t)) for t in range(task_id))
    rid = first_id + (seed % trials)
    environment_config = build_env_cfg(task_suite_name=suite_name, specific_reset_id=rid, seed=seed, max_episode_steps=max_episode_steps)
    return LiberoEnv(cfg=environment_config, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)


# Facade implementing the environments.simulation.libero.robot_connection_and_control.robot_command_client protocol


class LiberoEnvFacade(BaseEnvFacade):
    """将 RLinf LIBERO 环境封装为返回 CPU NumPy 数据的 RPC 服务。"""

    def __init__(self, env: LiberoEnv, *, meta: dict):
        self._env = env
        self._env_idx = 0
        self._closed = False
        # 客户端核对任务与种子，拒绝连接配置不匹配的服务。
        self._meta = dict(meta)
        super().__init__()

    def register_rpc_methods(self) -> None:
        super().register_rpc_methods()
        self._rpc.update({
            "env.raw_obs": self.raw_obs,
            "env.render_camera": self.render_camera,
            "env.get_camera_meta": self.get_camera_meta,
            "env.get_task_language": self.get_task_language,
        })
        self._readonly_methods.add("env.get_task_language")

    def _strip(self, v):
        """移除单环境数据的首个批次维度，保留可选空值。"""
        if v is None:
            return None
        return v[self._env_idx]

    def _strip_obs(self, obs: dict) -> dict:
        """移除 LIBERO 观测各字段的环境维度。"""
        return {k: self._strip(v) for k, v in obs.items()}

    def _expand_action(self, action) -> np.ndarray:
        """为单步动作添加环境维度。"""
        return np.asarray(action)[None]

    def _expand_chunk(self, actions) -> np.ndarray:
        """为动作块添加环境维度。"""
        return np.asarray(actions)[None]

    def reset(self):
        observation, info = self._env.reset()
        observation = self._strip_obs(to_numpy_tree(observation))
        return observation, to_numpy_tree(info)

    def step(self, action):
        observation, rew, terminated, truncated, info = self._env.step(self._expand_action(action))
        observation = self._strip_obs(to_numpy_tree(observation))
        terminated = self._strip(to_numpy_tree(terminated))
        truncated = self._strip(to_numpy_tree(truncated))
        return (observation, self._strip(to_numpy_tree(rew)), terminated, truncated, to_numpy_tree(info))

    def chunk_step(self, actions, *, return_all_frames: bool = False):
        """通过单次 RPC 执行完整动作块。"""
        observations, rew, terminated, truncated, info = self._env.chunk_step(self._expand_chunk(actions))
        observations = [self._strip_obs(to_numpy_tree(o)) for o in observations]
        terminated = self._strip(to_numpy_tree(terminated))
        truncated = self._strip(to_numpy_tree(truncated))
        observation_field = observations if return_all_frames else observations[-1]
        return (observation_field, self._strip(to_numpy_tree(rew)), terminated, truncated, to_numpy_tree(info))

    def raw_obs(self) -> dict:
        return to_numpy_tree(self._env.current_raw_obs[self._env_idx])

    def get_action_spec(self) -> dict:
        """返回当前单臂 OSC 动作布局和原生边界。"""
        worker = self._env.env.workers[self._env_idx]
        low, high = worker.env_call("__getattribute__", args=["action_spec"], target="robosuite")
        robot_config = worker.env_call("__getattribute__", args=["robot_configs"], target="robosuite")[0]
        # Standard LIBERO uses a composite controller; LIBERO-plus uses
        # robosuite 1.4's single arm controller configuration.
        if "composite_controller_config" in robot_config:
            arm = robot_config["composite_controller_config"]["body_parts"]["right"]
            frame = arm.get("input_ref_frame", "base")
            mode = arm.get("input_type", "delta")
        else:
            arm = robot_config["controller_config"]
            frame = "world"
            mode = "delta" if arm.get("control_delta", True) else "absolute"
        impedance = arm.get("impedance_mode", "fixed")
        gains = {"fixed": "", "variable_kp": "6 stiffness gains, then ", "variable": "6 damping ratios, 6 stiffness gains, then "}[impedance]
        description = (
            f"Native {arm['type']} action: {gains}"
            "[x, y, z, rx, ry, rz], then gripper. "
            f"Arm commands use the {frame} reference frame and {mode} control; "
            "rotation is an axis-angle vector, not Euler angles. "
        )
        if mode == "delta":
            description += (
                "Arm inputs are normalized controller commands, linearly mapped "
                f"from input_min={arm['input_min']} / input_max={arm['input_max']} "
                f"to output_min={arm['output_min']} / output_max={arm['output_max']} "
                "(xyz in metres per action; rotation in radians per action). "
            )
        else:
            description += "Arm inputs are absolute xyz in metres and axis-angle in radians. "
        description += "Gripper: -1 opens, +1 closes, 0 keeps the current command."
        return {"default": box_action_spec(low, high, description)}

    def get_env_meta(self) -> dict:
        """返回服务启动时的元数据。"""
        return dict(self._meta)

    def close(self) -> None:
        """仅释放一次服务持有的 LIBERO 环境。"""
        if self._closed:
            return
        self._env.env.close()
        self._closed = True

    def render_camera(self, camera_name: str = "agentview", height: int = 1024, width: int = 1024, depth: bool = False):
        return to_numpy_tree(self._env.render_camera(camera_name=camera_name, height=height, width=width, depth=depth))

    def get_camera_meta(self, camera_name: str = "agentview", height: int = 256, width: int = 256) -> dict | None:
        return to_numpy_tree(self._env.get_camera_meta(camera_name=camera_name, height=height, width=width))

    def get_task_language(self) -> str | None:
        return self._env.task_descriptions[self._env_idx]


# Main


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", type=str, default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--suite", type=str, default="libero_spatial")
    argument_parser.add_argument("--task", type=int, default=9)
    argument_parser.add_argument("--seed", type=int, default=0)
    argument_parser.add_argument("--max-episode-steps", type=int, default=10000)
    argument_parser.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    argument_parser.add_argument(
        "--cuda-device", type=int, default=None, help="GPU device to pin MuJoCo EGL rendering and the torch default device to (physical CUDA ordinal)."
    )
    command_line_options = argument_parser.parse_args()

    if command_line_options.cuda_device is not None:
        # 不覆盖 CUDA_VISIBLE_DEVICES，避免 robosuite 混淆 EGL 与 CUDA 序号；分别设置渲染与计算设备。
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None:
            logger.warning(
                "CUDA_VISIBLE_DEVICES=%s is set; clearing it and pinning via "
                "MUJOCO_EGL_DEVICE_ID + torch.cuda.set_device(--cuda-device=%s) "
                "instead (robosuite's CVD assertion is incompatible with EGL<->CUDA mapping)",
                prev,
                command_line_options.cuda_device,
            )
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        from harnessvla.utils.select_render_device import configure_egl_device

        configure_egl_device(command_line_options.cuda_device)
        import torch

        torch.cuda.set_device(command_line_options.cuda_device)

    raw_env = make_env(
        command_line_options.task, command_line_options.seed, suite_name=command_line_options.suite, max_episode_steps=command_line_options.max_episode_steps
    )
    facade = LiberoEnvFacade(
        raw_env,
        meta={
            "suite": command_line_options.suite,
            "task": command_line_options.task,
            "seed": command_line_options.seed,
            "max_episode_steps": command_line_options.max_episode_steps,
        },
    )
    try:
        facade.serve(
            transport=command_line_options.transport,
            host=command_line_options.host,
            port=command_line_options.port,
            parent_watch=command_line_options.parent_watch,
        )
    finally:
        facade.close()


if __name__ == "__main__":
    main()
