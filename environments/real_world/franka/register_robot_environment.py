# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""franka 接入，提供机器人注册描述、任务参数、提示词、运行服务与结果收尾钩子。"""

from __future__ import annotations
import argparse
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from environments.real_world.franka.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from environments.real_world.franka.robot_connection_and_control.load_robot_settings import set_robot_config_path, validate_calibration_sources
from environments.real_world.franka.robot_tasks.robot_task_descriptions import franka_tasks, get_franka_task
from harnessvla.action_models.am_runtime import add_am_args, select_am
from harnessvla.dashboard.dashboard_configuration import DashboardSpec
from harnessvla.dashboard.dashboard_events import DashboardEventSink, RuntimeStatusEvent
from harnessvla.environment_runtime.manage_robot_services import try_spawn_server, try_wait_server
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.memory import MemoryManager
from harnessvla.utils.manage_background_processes import ProcessDaemon, pick_free_port
from harnessvla.utils.project_paths_and_devices import get_memory_dir, get_repo_root
from harnessvla.utils.rpc import make_rpc_client
from harnessvla.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from harnessvla.utils.rpc import RpcClient


franka_dashboard_spec: DashboardSpec = {
    "task": {
        "command": "/harnessvla-task",
        "usage": "/harnessvla-task <task_id>",
        "fields": ({"name": "task_id", "kind": "integer", "minimum": 0, "suggestions": (0, 1)},),
        "display": "Franka task {task_id}",
        "output_slug": "franka_t{task_id}",
    },
    "runtime_components": ({"name": "env", "label": "FRANKA", "scope": "unique"}, {"name": "vla", "label": "VLA", "scope": "shared"}),
    "primitives": ("move_delta", "rotate_delta", "open_gripper", "close_gripper", "vla_grasp"),
}


def get_robot_spec() -> RobotSpec:
    """返回 Franka 标识、提示词、运行和 Dashboard 配置。"""
    from environments.real_world.franka.recorded_task_replay import replay_card

    return RobotSpec(
        name="franka",
        run_flash=replay_card,
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=add_robot_arguments,
        parse_config=parse_run_config,
        init_runtime=initialize_robot_runtime,
        resolve_dashboard=lambda args: franka_dashboard_spec,
        is_real_robot=True,
        supports_exploration=False,
    )


def get_toolkit(*, runtime_kwargs: dict[str, Any], dashboard_events: DashboardEventSink, config: RunConfig):
    """创建 Franka 工具集。"""
    from environments.real_world.franka.planner_tools.planner_tool_registration import FrankaToolkit

    memory = MemoryManager(root=config.prompt_vars.get("memory_dir") or get_memory_dir("franka"))
    return FrankaToolkit(runtime_kwargs=runtime_kwargs, dashboard_events=dashboard_events, memory=memory)


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    from environments.real_world.franka.recorded_task_replay.run_replay_plan import add_cli_args

    task = parser.add_argument_group("Task and scene")
    task.add_argument("--task-id", type=int, default=None if use_dashboard else 0, choices=sorted(franka_tasks))

    services = parser.add_argument_group("Environment services and devices")
    services.add_argument("--env-endpoint", default=None)
    services.add_argument("--robot-config", default=None)

    add_cli_args(parser)
    add_am_args(parser, platform="franka")


def parse_run_config(args: argparse.Namespace) -> RunConfig:
    select_am(args, "franka")
    set_robot_config_path(args.robot_config)
    # Fail fast before servers/planner start when easy_handeye YAMLs are
    # missing (e.g. the calibration has not been run on this machine).
    validate_calibration_sources()
    if args.task_id is None:
        raise ValueError("--task-id is required")
    from environments.real_world.franka.recorded_task_replay.run_replay_plan import prepare

    args._flash_options = prepare(args, "franka")
    task = get_franka_task(args.task_id)
    timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
    output_dir = Path(args.output_dir or get_repo_root() / "logs" / f"{timestamp}_franka_t{args.task_id}")
    constraints = "\n".join(f"{index}. {constraint}" for index, constraint in enumerate(task.constraints, 1))
    return RunConfig(
        recipe_tag=f"franka_t{args.task_id}",
        output_dir=output_dir,
        prompt_vars={"task_name": task.name, "instruction": task.instruction, "success_criteria": task.success_criteria, "constraints": constraints},
        task_desc={"task_id": args.task_id, "task_name": task.name},
    )


def env_server_command(args: argparse.Namespace, *, host: str, port: int) -> list[str]:
    task = get_franka_task(args.task_id)
    command = [
        sys.executable,
        "-m",
        "environments.real_world.franka.robot_connection_and_control.robot_command_server",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        "--task-description",
        task.instruction,
        "--parent-watch",
    ]
    if args.robot_config:
        command.extend(["--robot-config", args.robot_config])
    return command


def start_environment_server(args: argparse.Namespace, output_dir: Path) -> tuple[ProcessDaemon | None, RpcClient]:
    """启动或连接基于 RLinf 的 Franka 环境服务。"""
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(name="franka_env_server", cmd=env_server_command(args, host=host, port=port), log_path=str(output_dir / "franka_env_server.log"))
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def start_policy_server(args: argparse.Namespace, output_dir: Path) -> tuple[ProcessDaemon | None, RpcClient]:
    """连接外部管理的真实 Franka 模型服务。"""
    del output_dir
    return None, make_rpc_client(select_am(args, "franka").endpoint)


def initialize_robot_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink, components: set[str] | None
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """启动全部或指定 Franka 组件，仅连接已有模型端点。"""
    select_am(args, "franka")
    from environments.real_world.franka.robot_connection_and_control.robot_command_client import FrankaEnvClient
    from harnessvla.action_models.pi05_vla_client import Pi05VLAClient

    available_components = {"env", "vla"}
    selected_components = available_components if components is None else components
    unknown_components = selected_components.difference(available_components)
    if unknown_components:
        raise ValueError(f"unknown Franka runtime components: {sorted(unknown_components)}")

    needs_vla = args.am_endpoint is not None

    from environments.real_world.franka.recorded_task_replay.run_replay_plan import authorize_runtime

    if "env" in selected_components:
        authorize_runtime(args)
    starters = {"env": lambda: start_environment_server(args, output_dir), "vla": lambda: start_policy_server(args, output_dir)}
    connectors = {
        "env": lambda rpc: {"env": FrankaEnvClient(rpc), "task_description": get_franka_task(args.task_id).instruction},
        "vla": lambda rpc: {"model": Pi05VLAClient(rpc, embodiment="franka")},
    }

    owned_daemons: dict[str, ProcessDaemon] = {}
    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    for component, starter in starters.items():
        if component not in selected_components:
            continue
        if component == "vla" and not needs_vla:
            continue
        pending[component] = try_spawn_server(owned_daemons, dashboard_events, component, starter)

    runtime_kwargs: dict[str, Any] = {}
    for component, (daemon, rpc) in pending.items():
        component_kwargs = try_wait_server(owned_daemons, dashboard_events, component, rpc, daemon, 300.0, post_fn=partial(connectors[component], rpc))
        runtime_kwargs.update(component_kwargs)

    if "vla" in selected_components and not needs_vla:
        dashboard_events.emit(RuntimeStatusEvent("vla", "ready"))
        runtime_kwargs["model"] = None

    if getattr(args, "_flash_options", None) is not None:
        runtime_kwargs["flash_options"] = args._flash_options
    return list(owned_daemons.values()), runtime_kwargs
