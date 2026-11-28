# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，创建并持有机器人/仿真环境，将环境操作暴露为 RPC 服务。"""

from __future__ import annotations
import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any
import numpy as np

# Support direct execution from an HarnessVLA checkout before package imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from harnessvla.environment_runtime.env_facade_base import BaseEnvFacade
from harnessvla.utils.convert_arrays_to_numpy import to_numpy_tree
from harnessvla.utils.run_logging import get_logger

logger = get_logger("robotwin_env_server")


@lru_cache(maxsize=None)
def evaluation_language(task_config: str, task_name: str, seed: int) -> str | None:
    """读取指定标准评测回合的公开任务语言。"""
    table_path = Path(__file__).resolve().parents[1] / "test_scenes" / f"{task_config}.json"
    if not table_path.is_file():
        return None
    table = json.loads(table_path.read_text())
    matches = [entry["task_language"] for entry in table.get("tasks", {}).get(task_name, []) if int(entry["seed"]) == int(seed)]
    if len(matches) > 1:
        raise RuntimeError(f"duplicate RoboTwin language entries for {task_name} seed {seed}")
    if not matches:
        return None
    language = matches[0]
    if not isinstance(language, str) or not language.strip():
        raise RuntimeError(f"invalid RoboTwin language entry for {task_name} seed {seed}")
    return language.strip()


def teardown_env(env: Any) -> None:
    """兼容不同 RLinf 清理接口释放环境。"""
    offload = getattr(env, "offload", None)
    if callable(offload):
        offload(clear_cache=True)
        return

    close = getattr(env, "close", None)
    if callable(close):
        close(clear_cache=True)
        return

    raise RuntimeError(f"{type(env).__name__} provides neither callable offload() nor close() for teardown")


from omegaconf import OmegaConf  # noqa: E402
from robotwin.assets import validate_root  # noqa: E402
from robotwin.config import load_task_config  # noqa: E402
from environments.simulation.robotwin.register_robot_environment import RoboTwinActionType  # noqa: E402
from environments.simulation.robotwin.robot_connection_and_control.reward_compat import install_native_reward_compat  # noqa: E402
from environments.simulation.robotwin.robot_connection_and_control.simulated_task_environment import RoboTwinAgentEnv  # noqa: E402


class RoboTwinEnvFacade(BaseEnvFacade):
    """提供通用及带类型的 RoboTwin 环境 RPC。"""

    def __init__(self, env: Any, *, metadata: dict[str, Any]):
        self._env = env
        self._metadata = dict(metadata)
        super().__init__()

    def _strip_single_env_value(self, value: Any, name: str) -> Any:
        """移除单环境数据的首个批次维度。"""
        if value is None:
            return None
        if hasattr(value, "shape"):
            shape = tuple(value.shape)
            if not shape or shape[0] != 1:
                raise RuntimeError(f"{name} must have leading env dimension 1, got {shape}")
            return value[0]
        if isinstance(value, list):
            if len(value) != 1:
                raise RuntimeError(f"{name} must contain one environment, got {len(value)}")
            return value[0]
        raise RuntimeError(f"{name} is missing a single-environment batch dimension")

    def _strip_single_env_observation(self, observation: Any) -> dict[str, Any]:
        if not isinstance(observation, dict):
            raise TypeError(f"RoboTwin observation must be a mapping, got {observation!r}")
        return {key: self._strip_single_env_value(value, f"observation.{key}") for key, value in observation.items()}

    def _strip_single_signal(self, value: Any, name: str) -> Any:
        if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
            value = value.detach().cpu().numpy()
        array = np.asarray(value).reshape(-1)
        if array.size != 1:
            raise RuntimeError(f"{name} must contain one environment, got {array.shape}")
        return array[0].item()

    def register_rpc_methods(self) -> None:
        super().register_rpc_methods()
        self._rpc["env.plan_arm_path"] = self.plan_arm_path

    def get_action_spec(self) -> dict[str, Any]:
        """返回当前运行环境的原生动作布局。"""
        return self._env.get_action_spec()

    def get_env_meta(self) -> dict[str, Any]:
        """返回用于端点兼容性检查的不可变标识。"""
        return dict(self._metadata)

    def close(self):
        teardown_env(self._env)

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        seed = int(self._metadata["seed"])
        observation, info = self._env.reset(env_idx=[0], env_seeds=[seed])
        episode_status = info["episode_status"]
        if episode_status["actual_seed"] != seed:
            raise RuntimeError(f"RoboTwin exact seed mismatch: requested {seed}, initialized {episode_status['actual_seed']}")
        instruction_source = "native"
        task_name = self._metadata.get("task_name")
        task_config = self._metadata.get("task_config")
        if isinstance(task_name, str) and isinstance(task_config, str):
            published = evaluation_language(task_config, task_name, seed)
            if published is not None:
                self._env.set_task_language(published, env_id=0)
                instruction_source = "evaluation_seed_table"
        instruction = self._env.get_task_language(0)
        info["requested_seed"] = seed
        info["instruction"] = instruction
        info["instruction_source"] = instruction_source
        return self._strip_single_env_observation(observation), info

    def step(self, action, *, action_type: RoboTwinActionType = "qpos") -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        expected_dim = 14 if action_type == "qpos" else 16
        array = np.asarray(action, dtype=np.float64)
        if array.shape != (expected_dim,):
            raise ValueError(f"RoboTwin common action must have shape ({expected_dim},)")
        if not np.isfinite(array).all():
            raise ValueError("RoboTwin common action must contain only finite values")
        observation, reward, terminated, truncated, info = self._env.step(array, action_type=action_type)
        return (
            self._strip_single_env_observation(observation),
            self._strip_single_signal(reward, "reward"),
            bool(self._strip_single_signal(terminated, "terminated")),
            bool(self._strip_single_signal(truncated, "truncated")),
            info,
        )

    def chunk_step(self, actions, *, action_type: RoboTwinActionType = "qpos", return_all_frames: bool = False) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        expected_dim = 14 if action_type == "qpos" else 16
        array = np.asarray(actions, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != expected_dim:
            raise ValueError(f"RoboTwin common actions must have shape [N,{expected_dim}], N >= 1")
        if not np.isfinite(array).all():
            raise ValueError("RoboTwin common actions must contain only finite values")
        observation_list, rewards, terminated, truncated, info_list = self._env.chunk_step(array, action_type=action_type, return_all_frames=return_all_frames)
        if len(observation_list) != 1 or len(info_list) != 1:
            raise RuntimeError(f"RoboTwin chunk_step must return one environment, got {len(observation_list)} obs / {len(info_list)} info")
        observation = observation_list[0]
        if return_all_frames:
            observation = {"frames": observation["frames"], "final": self._strip_single_env_observation(observation["final"])}
        else:
            observation = self._strip_single_env_observation(observation)
        return (observation, np.asarray(rewards)[0], np.asarray(terminated, dtype=bool)[0], np.asarray(truncated, dtype=bool)[0], info_list[0])

    def render_camera(self, camera_name: str, depth: bool = False) -> Any:
        return self._env.render_camera(camera_name, depth=depth, env_id=0)

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        return self._env.get_camera_meta(camera_name, env_id=0)

    def get_task_language(self) -> str:
        return self._env.get_task_language(env_id=0)

    def plan_arm_path(self, arm: str, target_pose) -> dict[str, Any]:
        return self._env.plan_arm_path(0, arm, target_pose)

    def _dispatch(self, method: str, args: tuple, kwargs: dict) -> Any:
        return to_numpy_tree(super()._dispatch(method, args, kwargs))


def build_env_cfg(*, task_name: str, task_config: str, seed: int, assets_path: str, max_episode_steps: int = 10000) -> Any:
    """根据打包资源构建单环境 RLinf 配置。"""
    native_task_config = OmegaConf.create(load_task_config(task_config))
    step_limit = int(max_episode_steps)
    native_task_config.task_name = task_name
    native_task_config.task_config = task_config
    native_task_config.step_lim = step_limit
    native_task_config.ckpt_setting = "hybrid_lingbot"
    native_task_config.policy_name = "hybrid_lingbot"
    native_task_config.planner_backend = "curobo"
    native_task_config.eval_video_log = False
    native_task_config.render_freq = 0

    return OmegaConf.create({
        "env_type": "robotwin",
        "initial_env_seeds": [int(seed)],
        "auto_reset": False,
        "ignore_terminations": False,
        "reward_coef": 1.0,
        "use_custom_reward": True,
        "use_rel_reward": True,
        "center_crop": False,
        "seed": seed,
        "group_size": 1,
        "use_fixed_reset_state_ids": True,
        "max_steps_per_rollout_epoch": step_limit,
        "max_episode_steps": step_limit,
        "is_eval": True,
        "assets_path": assets_path,
        "seeds_path": None,
        "video_cfg": {"save_video": False, "info_on_video": False, "video_base_dir": None},
        "enable_offload": False,
        "task_config": native_task_config,
    })


def make_env(task_name: str, task_config: str, seed: int, assets_path: str, max_episode_steps: int = 10000) -> RoboTwinAgentEnv:
    """创建本次运行唯一持有仿真器的环境对象。"""
    # Temporary workaround for the pinned RoboTwin place_fan reward-construction
    # bug. Remove after the RoboTwin dependency includes the upstream fix.
    install_native_reward_compat(task_name)
    assets_identity = validate_root(assets_path)
    resolved_assets_path = Path(assets_identity["root"])
    os.environ["ROBOTWIN_ASSETS_PATH"] = str(resolved_assets_path)
    os.environ["ROBOTWIN_ASSETS_ROOT"] = str(resolved_assets_path)
    logger.info("RoboTwin assets: %s", assets_identity)
    print(f"robotwin_assets {json.dumps(assets_identity, sort_keys=True)}", flush=True)
    environment_config = build_env_cfg(
        task_name=task_name, task_config=task_config, seed=seed, assets_path=str(resolved_assets_path), max_episode_steps=max_episode_steps
    )
    return RoboTwinAgentEnv(cfg=environment_config, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None, record_metrics=False)


def main() -> None:
    from environments.simulation.robotwin.register_robot_environment import robotwin_task_configs

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--task-name", required=True)
    argument_parser.add_argument("--task-config", choices=robotwin_task_configs, required=True)
    argument_parser.add_argument("--seed", type=int, required=True)
    argument_parser.add_argument("--max-episode-steps", type=int, default=10000, help="Episode action budget for the HarnessVLA RoboTwin agent runtime.")
    argument_parser.add_argument("--assets-path", required=True)
    argument_parser.add_argument("--parent-watch", action="store_true")
    command_line_options = argument_parser.parse_args()

    environment = make_env(
        command_line_options.task_name,
        command_line_options.task_config,
        command_line_options.seed,
        command_line_options.assets_path,
        command_line_options.max_episode_steps,
    )
    from environments.simulation.robotwin.register_robot_environment import env_runtime_contract

    facade = RoboTwinEnvFacade(
        environment,
        metadata=env_runtime_contract(
            task_name=command_line_options.task_name,
            task_config=command_line_options.task_config,
            seed=command_line_options.seed,
            max_episode_steps=command_line_options.max_episode_steps,
        ),
    )
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
