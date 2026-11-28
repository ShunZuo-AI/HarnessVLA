# Copyright 2026 The HarnessVLA Authors.
# SPDX-License-Identifier: Apache-2.0
"""注册关节观测任务及其只读工具。"""

import argparse
from pathlib import Path
import yaml
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.memory import MemoryManager
from harnessvla.session import EnvState
from harnessvla.tools import Toolkit, ToolResult, tool
from .read_joint_position import joint_angle, read_joint_state


class JointToolkit(Toolkit):
    def __init__(self, *, settings, live, **options):
        super().__init__(**options)
        self.settings = settings
        self.live = live
        self.has_read_angle = False
        self.add_tool(self.read_joint_position)

    @tool(readonly=True)
    def read_joint_position(self) -> ToolResult:
        """读取配置中指定的旋转关节，返回关节名、弧度值和数据来源。"""
        name = self.settings["joint_name"]
        state = read_joint_state(self.settings["joint_state_topic"], self.live)
        angle = joint_angle(state, name)
        self.has_read_angle = True
        return ToolResult(data={"joint": name, "angle_rad": angle, "source": "ros2" if self.live else "sample"})

    def solved(self) -> bool:
        """检查本次任务是否读到有效角度。"""
        return self.has_read_angle


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    """注册设备配置路径和真机读取开关。"""
    parser.add_argument("--robot-config", type=Path, default=Path(__file__).with_name("robot_settings.yaml"))
    parser.add_argument("--live", action="store_true", help="Read one ROS 2 message from the configured topic.")


def parse_run_config(args) -> RunConfig:
    """为关节读取任务分配运行目录。"""
    return RunConfig(
        recipe_tag="joint_reading", output_dir=Path(args.output_dir or "logs/joint-reading"), prompt_vars={}, task_desc={"task": "read_joint_position"}
    )


def load_robot_settings(args, output_dir, dashboard_events, components):
    """加载设备参数，由工具在调用时读取消息。"""
    return [], {"settings": yaml.safe_load(args.robot_config.read_text(encoding="utf-8")), "live": args.live}


def get_robot_spec() -> RobotSpec:
    """声明启动参数、提示词和任务入口。"""
    prompts = PromptBundle(system=lambda variables: "使用关节读取工具，并注明数据来源。", user=lambda variables: "读取配置中的关节，报告角度和单位。")
    return RobotSpec(
        name="my_arm", prompts=prompts, add_cli_args=add_robot_arguments, parse_config=parse_run_config, init_runtime=load_robot_settings, is_real_robot=True
    )


def get_toolkit(*, runtime_kwargs, dashboard_events, config) -> JointToolkit:
    """将当前设备设置绑定到工具集。"""
    return JointToolkit(
        **runtime_kwargs, dashboard_events=dashboard_events, state=EnvState(config.output_dir), memory=MemoryManager(config.output_dir / "memory")
    )
