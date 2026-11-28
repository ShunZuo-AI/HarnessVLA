# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""启动官方 LingBot-VLA WebSocket 推理服务。"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import Any

# Support direct execution from an HarnessVLA checkout before package imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from environments.simulation.robotwin.register_robot_environment import model_spec, vla_runtime_contract
from harnessvla.robots.components.am_facade_base import BaseVLAFacade
from harnessvla.utils.manage_background_processes import watch_parent_death


def on_parent_death() -> None:
    """父进程关闭标准输入时输出标记并退出。"""
    print("parent_watch_triggered=true", flush=True)
    os._exit(0)


class LingBotVLAFacade(BaseVLAFacade):
    """将 LingBot 原生策略接入公共 VLA 服务。"""

    def __init__(self, policy: Any):
        self._policy = policy
        super().__init__()

    def predict(self, obs, options=None):
        del options
        return self._policy.infer(obs)

    def infer(self, obs):
        """提供 WebSocket 策略服务要求的兼容入口。"""
        return self._dispatch("vla.predict", (obs, None), {})


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Start the official LingBot-VLA WebSocket policy server")
    argument_parser.add_argument("--model-path", required=True)
    argument_parser.add_argument("--norm-path", required=True)
    argument_parser.add_argument("--use-length", type=int, default=model_spec.use_length)
    argument_parser.add_argument("--port", type=int, required=True)
    argument_parser.add_argument("--num-denoising-step", type=int, default=10)
    argument_parser.add_argument("--use-compile", action="store_true")
    argument_parser.add_argument("--parent-watch", action="store_true", help="Exit this launcher when the parent process closes stdin.")
    argument_parser.add_argument("--lingbot-robot-config", type=Path, required=True, help="Path to the LingBot FeatureTransform robot config YAML.")
    command_line_options = argument_parser.parse_args()

    robot_config = command_line_options.lingbot_robot_config.expanduser().resolve()
    if not robot_config.is_file():
        raise FileNotFoundError(f"LingBot robot config not found: {robot_config}")

    if command_line_options.parent_watch:
        # The upstream server has no shutdown API. Ending this process when its
        # parent exits releases the socket and CUDA context.
        watch_parent_death(on_parent_death)

    from deploy.lingbot_vla_policy import LingbotVLAServer
    from deploy.websocket_policy_server import WebsocketPolicyServer

    native_policy = LingbotVLAServer(
        command_line_options.model_path,
        use_length=command_line_options.use_length,
        robot_norm_path=command_line_options.norm_path,
        num_denoising_step=command_line_options.num_denoising_step,
        use_compile=command_line_options.use_compile,
        robot_config=robot_config,
    )
    policy = LingBotVLAFacade(native_policy)
    WebsocketPolicyServer(policy, port=command_line_options.port, metadata=vla_runtime_contract()).serve_forever()


if __name__ == "__main__":
    main()
