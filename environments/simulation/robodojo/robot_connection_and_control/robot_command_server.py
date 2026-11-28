# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""仿真服务进程入口，解析参数、构建 RLinf 配置、创建 RoboDojo 环境并启动 RPC。"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from omegaconf import OmegaConf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from environments.simulation.robodojo.robot_connection_and_control.env_facade import RoboDojoEnvFacade  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(description="RoboDojo Isaac Sim env RPC server")
    argument_parser.add_argument("--task", default="put_bottles_into_dustbin")
    argument_parser.add_argument("--layout", type=int, default=0, help="Layout index within seed group")
    argument_parser.add_argument("--seed", type=int, default=0, help="Official layout group")
    argument_parser.add_argument("--env-cfg-type", default="arx_x5")
    argument_parser.add_argument("--cuda-device", type=int, default=0)
    argument_parser.add_argument("--num-envs", type=int, default=1)
    argument_parser.add_argument("--max-episode-steps", type=int, default=700)
    argument_parser.add_argument("--save-dir", default=os.getcwd())
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--video-dir", default=None, help="Directory for per-camera episode mp4 files")
    argument_parser.add_argument(
        "--random", action="store_true", help="Sample a fresh random scene layout per episode (random template + fresh env seed, official-eval style)"
    )
    argument_parser.add_argument("--transport", choices=["http", "socket"], default="http")
    argument_parser.add_argument("--parent-watch", action="store_true")
    argument_parser.add_argument("--mode", choices=["dev", "eval-fair"], default="dev")

    argument_parser.add_argument("--source-root", default=None)
    argument_parser.add_argument("--headless", action="store_true")
    argument_parser.add_argument("--enable_cameras", action="store_true")
    argument_parser.add_argument("--kit_args", default="")
    return argument_parser


def build_config(args: argparse.Namespace):
    """将命令行配置转换为 RLinf 封装和任务配置。"""

    if args.num_envs != 1:
        raise ValueError("RoboDojo RPC serves exactly one environment")
    return OmegaConf.create({
        "seed": args.layout,
        "group_size": 1,
        "auto_reset": False,
        "ignore_terminations": False,
        "use_rel_reward": False,
        "use_custom_reward": False,
        "use_fixed_reset_state_ids": True,
        "max_episode_steps": args.max_episode_steps,
        "task_config": {
            "task_name": args.task,
            "env_cfg_type": args.env_cfg_type,
            "source_root": args.source_root,
            "cuda_device": args.cuda_device,
            "save_dir": args.save_dir,
            "headless": args.headless,
            "kit_args": args.kit_args,
            "random": args.random,
            "max_episode_steps": args.max_episode_steps,
        },
    })


def main() -> None:
    command_line_options = build_parser().parse_args()
    config = build_config(command_line_options)
    from environments.simulation.robodojo.robot_connection_and_control.simulated_action_environment import RoboDojoAgentEnv

    environment = RoboDojoAgentEnv(
        config,
        video_dir=command_line_options.video_dir or "",
        meta={
            "action_protocol_version": 1,
            "task": command_line_options.task,
            "layout": command_line_options.layout,
            "seed": command_line_options.seed,
            "env_cfg_type": command_line_options.env_cfg_type,
            "device_id": command_line_options.cuda_device,
            "num_envs": command_line_options.num_envs,
            "max_episode_steps": command_line_options.max_episode_steps,
            "random": command_line_options.random,
            **({"mode": "eval-fair"} if command_line_options.mode == "eval-fair" else {}),
        },
    )
    try:
        RoboDojoEnvFacade(environment).serve(
            transport=command_line_options.transport,
            host=command_line_options.host,
            port=command_line_options.port,
            parent_watch=command_line_options.parent_watch,
        )
    finally:
        environment.close()


if __name__ == "__main__":
    main()
