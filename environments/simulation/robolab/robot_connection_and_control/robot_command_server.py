# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robolab 接入，创建并持有机器人/仿真环境，将环境操作暴露为 RPC 服务。"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Any
import numpy as np
from omegaconf import OmegaConf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from harnessvla.robots.components.action_spec import box_action_spec, validate_action  # noqa: E402
from harnessvla.robots.components.env_facade_base import BaseEnvFacade  # noqa: E402
from harnessvla.utils.convert_arrays_to_numpy import to_numpy_tree  # noqa: E402
from harnessvla.utils.rpc.main_thread_serve import MainThreadServeMixin  # noqa: E402
from harnessvla.utils.run_logging import init_output_dir  # noqa: E402


def make_env(task: str, seed: int, device: str, output_dir: str) -> Any:
    """按原生任务时限创建 RLinf 环境。"""
    from harnessvla.robot_runtime import RoboLabEnv

    config = OmegaConf.create({
        "auto_reset": False,
        "ignore_terminations": False,
        "max_episode_steps": None,
        "seed": seed,
        "init_params": {
            "task": task,
            "device": device,
            "output_dir": output_dir,
            "renderer": "realtime",
            "kit_args": ("--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"),
            "enable_subtask": True,
        },
    })
    return RoboLabEnv(cfg=config, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)


class RoboLabEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """适配批量 RLinf 观测并串行访问仿真器连接。"""

    def __init__(self, env: Any, meta: dict[str, Any]):
        self.env = env
        self.meta = meta
        super().__init__()

    def register_rpc_methods(self) -> None:
        super().register_rpc_methods()
        self._rpc["env.get_status"] = self.get_status
        self._readonly_methods.add("env.get_status")

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self.meta)

    def get_action_spec(self) -> dict[str, dict[str, Any]]:
        return {
            "default": box_action_spec(
                self.env.action_bounds["low"], self.env.action_bounds["high"], "DROID joint positions: seven arm joints followed by the gripper command."
            )
        }

    @staticmethod
    def _observation(raw: dict[str, Any]) -> dict[str, Any]:
        return {key: value[0] for key, value in to_numpy_tree(raw).items()}

    def reset(self) -> dict[str, Any]:
        observation, _ = self.env.reset()
        return self._observation(observation)

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict]:
        status = self.get_status()
        if status["terminated"] or status["truncated"]:
            raise RuntimeError("RoboLab episode has ended")
        validated = validate_action(action, self.get_action_spec()["default"])
        observation, reward, terminated, truncated, _ = self.env.step(validated[None])
        return (self._observation(observation), float(reward[0]), bool(terminated[0]), bool(truncated[0]), self.get_status())

    def chunk_step(self, actions: Any, *, return_all_frames: bool = False) -> tuple[Any, float, bool, bool, dict]:
        array = np.asarray(actions, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 8 or not len(array):
            raise ValueError("RoboLab actions must have shape [steps, 8]")
        frames = []
        result = None
        for action in array:
            result = self.step(action)
            if return_all_frames:
                frames.append(result[0])
            if result[2] or result[3]:
                break
        assert result is not None
        return (frames if return_all_frames else result[0], *result[1:])

    def get_status(self) -> dict[str, Any]:
        return self.env.get_status()[0]

    def get_task_language(self) -> str:
        return self.env.task_descriptions[0]

    def render_camera(self, camera_name: str) -> np.ndarray:
        return self.env.render_camera(camera_name)

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        return self.env.get_camera_meta(camera_name)

    def close(self) -> None:
        self.env.close()


def main() -> None:
    """启动 RPC 服务，Isaac 子进程由 RLinf 管理。"""
    argument_parser = argparse.ArgumentParser(description="RoboLab HarnessVLA environment server")
    argument_parser.add_argument("--task", required=True)
    argument_parser.add_argument("--seed", type=int, default=0)
    argument_parser.add_argument("--device", default="cuda:0")
    argument_parser.add_argument("--output-dir", required=True)
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, required=True)
    argument_parser.add_argument("--parent-watch", action="store_true")
    command_line_options = argument_parser.parse_args()
    init_output_dir(command_line_options.output_dir)

    environment = make_env(command_line_options.task, command_line_options.seed, command_line_options.device, command_line_options.output_dir)
    try:
        facade = RoboLabEnvFacade(environment, {"task": command_line_options.task, "seed": command_line_options.seed})
        facade.serve(transport="http", host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch)
    finally:
        environment.close()


if __name__ == "__main__":
    main()
