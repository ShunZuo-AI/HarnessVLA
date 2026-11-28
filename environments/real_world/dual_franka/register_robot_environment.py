# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将双臂 Franka 的任务参数、运行服务和工具集注册到 HarnessVLA。"""

from __future__ import annotations
import argparse
import os
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from environments.real_world.dual_franka.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from environments.real_world.dual_franka.robot_tasks.dual_arm_task_descriptions import dual_franka_tasks, get_dual_franka_task
from environments.real_world.dual_franka.robot_tasks.prepare_task_run import parse_run_config, task_recipe_tag
from harnessvla.action_models.am_runtime import AMConfig, add_am_args, select_am
from harnessvla.dashboard.dashboard_configuration import DashboardSpec
from harnessvla.dashboard.dashboard_events import DashboardEventSink, RuntimeStatusEvent
from harnessvla.environment_runtime.manage_robot_services import try_spawn_server, try_wait_server
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.memory import MemoryManager
from harnessvla.utils.manage_background_processes import ProcessDaemon, pick_free_port
from harnessvla.utils.project_paths_and_devices import add_cuda_device_arg, cuda_device_arguments, get_memory_dir, get_repo_root
from harnessvla.utils.rpc import make_rpc_client
from harnessvla.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from harnessvla.utils.rpc import RpcClient


dual_franka_dashboard_spec: DashboardSpec = {
    "task": {
        "command": "/harnessvla-task",
        "usage": "/harnessvla-task <task_id>",
        "fields": ({"name": "task_id", "kind": "integer", "minimum": 0, "suggestions": tuple(str(key) for key in sorted(dual_franka_tasks))},),
        "display": "Dual Franka task {task_id}",
        "output_slug": "dual_franka_t{task_id}",
    },
    "runtime_components": (
        {"name": "env", "label": "DUAL FRANKA", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared"},
        {"name": "sam3", "label": "SAM3", "scope": "shared"},
    ),
    "primitives": ("move_delta", "rotate_delta", "open_gripper", "close_gripper", "recover_joint_posture", "vla_right_grasp", "vla_handoff", "vla_left_place"),
}


def get_robot_spec() -> RobotSpec:
    """返回双臂 Franka 标识、提示词和运行配置。"""
    return RobotSpec(
        name="dual_franka",
        run_flash=run_saved_plan,
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=add_robot_arguments,
        parse_config=parse_run_config,
        init_runtime=initialize_robot_runtime,
        resolve_dashboard=lambda args: dual_franka_dashboard_spec,
        is_real_robot=True,
        supports_exploration=True,
        supports_human_interactive_exploration=True,
    )


def run_saved_plan(toolkit: Any, cell_tag: str, note: Callable[[str], None]) -> dict[str, Any]:
    """将任务记忆名称关联到 Flash 卡中的任务标识。"""
    from environments.real_world.franka.recorded_task_replay.run_replay_plan import replay_card

    card_tag = toolkit.flash_options["card"]["task"]
    task_id = int(card_tag.removeprefix("dual_franka_t"))
    if cell_tag != task_recipe_tag(task_id):
        raise ValueError("Flash plan does not match the selected task")
    return replay_card(toolkit, card_tag, note)


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
    operator_input: Callable[[str, Callable[[], None]], str | None] | None = None,
):
    """创建双臂 Franka 工具集。"""
    from environments.real_world.dual_franka.planner_tools.planner_tool_registration import DualFrankaToolkit

    explore = mode == "exploration"
    memory = MemoryManager(
        root=config.prompt_vars.get("memory_dir") or get_memory_dir("dual_franka"),
        memory_access="inbox_write" if explore else "read_only",
        inbox_cell_tag=config.recipe_tag if explore else None,
    )
    return DualFrankaToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        operator_input=operator_input,
    )


def add_runtime_cli_args(parser: argparse.ArgumentParser) -> None:
    """注册服务连接与部署参数。"""
    parser.set_defaults(_flash_options=None)

    services = parser.add_argument_group("Environment services and devices")
    add_cuda_device_arg(services)
    services.add_argument("--env-endpoint", default=None)
    services.add_argument("--robot-config", default=None)

    tools = parser.add_argument_group("Tools and observations")
    tools.add_argument(
        "--sam3-endpoint",
        default=None,
        help=(
            "[protocol://]host:port of an existing SAM3 server "
            "(protocol=http|socket, defaults to http). If unset, local SAM3 "
            "auto-start is used only when SAM3_CHECKPOINT_PATH is set."
        ),
    )
    tools.add_argument(
        "--sam3-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local SAM3 service; may share GPUs with other services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )

    add_am_args(parser, platform="dual_franka")


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    from environments.real_world.franka.recorded_task_replay.run_replay_plan import add_cli_args

    task = parser.add_argument_group("Task and scene")
    task.add_argument("--task-id", type=int, default=None if use_dashboard else 0, choices=sorted(dual_franka_tasks))

    exploration = parser.add_argument_group("Environment memory and exploration")
    exploration.add_argument(
        "--auto-merge-memory", action=argparse.BooleanOptionalAction, default=True, help="Merge exploration output into layered memory (default: enabled)."
    )
    exploration.add_argument("--explore-attempts-per-session", type=int, default=3, help="Real-robot exploration attempts per planner session (default: 3).")
    exploration.add_argument("--explore-sessions", type=int, default=1, help="Independent planner sessions per real-robot exploration run (default: 1).")

    add_cli_args(parser)
    add_runtime_cli_args(parser)


def env_server_command(args: argparse.Namespace, *, host: str, port: int, task_description: str | None = None) -> list[str]:
    if task_description is None:
        task_description = get_dual_franka_task(args.task_id).instruction
    command = [
        sys.executable,
        "-m",
        "environments.real_world.dual_franka.robot_connection_and_control.robot_command_server",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        "--task-description",
        task_description,
        "--parent-watch",
    ]
    if args.robot_config:
        command.extend(["--robot-config", args.robot_config])
    return command


def vla_server_command(am: AMConfig, *, host: str, port: int) -> list[str]:
    command = [
        "-m",
        "harnessvla.action_models.pi05_vla_server",
        "--embodiment",
        "dual_franka",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        "--model-path",
        am.checkpoint,
        *am.model_arguments,
        "--parent-watch",
    ]
    return command


def start_environment_server(args: argparse.Namespace, output_dir: Path, *, task_description: str | None = None) -> tuple[ProcessDaemon | None, RpcClient]:
    """启动或连接 RLinf 双臂 Franka 环境服务。"""
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="dual_franka_env_server",
        cmd=env_server_command(args, host=host, port=port, task_description=task_description),
        # Ray 节点使用预置环境，禁用自动 uv hook，避免工作进程启动超时。
        env_overrides={"RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0"},
        log_path=str(output_dir / "dual_franka_env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def start_policy_server(args: argparse.Namespace, output_dir: Path) -> tuple[ProcessDaemon | None, RpcClient]:
    """启动或连接双臂 Franka 模型服务。"""
    am = select_am(args, "dual_franka")
    if am.endpoint is not None:
        return None, make_rpc_client(am.endpoint)
    if not am.checkpoint or not am.model_arguments:
        raise ValueError("dual-Franka VLA needs --am-checkpoint and --pi05-repo-id or --pi05-norm-stats-path (or PI05_CHECKPOINT_PATH and DUAL_FRANKA_REPO_ID)")
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(vla_server_command(am, host=host, port=port), output_dir, name="dual_franka_vla_server")
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def start_segmentation_server(args: argparse.Namespace, output_dir: Path) -> tuple[ProcessDaemon | None, RpcClient]:
    """启动或连接共享 SAM3 分割服务。"""
    if args.sam3_endpoint is not None:
        return None, make_rpc_client(args.sam3_endpoint)
    if not os.environ.get("SAM3_CHECKPOINT_PATH"):
        raise ValueError("dual-Franka SAM3 auto-start requires SAM3_CHECKPOINT_PATH, or pass --sam3-endpoint to attach to an existing SAM3 server")
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="sam3_server",
        cmd=[
            sys.executable,
            str(get_repo_root() / "harnessvla" / "visual_perception" / "sam3_server.py"),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *cuda_device_arguments(args, "sam3"),
        ],
        log_path=str(output_dir / "sam3_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def initialize_robot_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
    *,
    task_description: str | None = None,
    vla_instruction: str | None = None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """启动全部或指定双臂 Franka 运行组件。"""
    select_am(args, "dual_franka")
    from environments.real_world.dual_franka.robot_connection_and_control.robot_command_client import DualFrankaEnvClient
    from harnessvla.action_models.pi05_vla_client import Pi05VLAClient
    from harnessvla.visual_perception.sam3_client import Sam3Client

    available = {"env", "vla", "sam3"}
    selected = available if components is None else components
    unknown = selected.difference(available)
    if unknown:
        raise ValueError(f"unknown dual-Franka runtime components: {sorted(unknown)}")

    needs_vla = args.am_endpoint is not None
    if task_description is not None:
        needs_vla = needs_vla or vla_instruction is not None
    elif args.task_id is not None:
        task = get_dual_franka_task(args.task_id)
        needs_vla = needs_vla or task.vla_instruction is not None
    else:
        needs_vla = needs_vla or any(task.vla_instruction is not None for task in dual_franka_tasks.values())
    if options := args._flash_options:
        from environments.real_world.franka.recorded_task_replay.recorded_states_and_poses import vla_actions

        needs_vla = args.am_endpoint is not None or any(entry["action"] in vla_actions for entry in options["card"]["plan"])
    needs_sam3 = args.sam3_endpoint is not None or bool(os.environ.get("SAM3_CHECKPOINT_PATH"))

    from environments.real_world.franka.recorded_task_replay.run_replay_plan import authorize_runtime

    if "env" in selected:
        authorize_runtime(args)
    starters = {
        "env": lambda: start_environment_server(args, output_dir, task_description=task_description),
        "vla": lambda: start_policy_server(args, output_dir),
        "sam3": lambda: start_segmentation_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env": DualFrankaEnvClient(rpc, reset_on_connect=bool(args._flash_options)),
            "task_description": task_description if task_description is not None else get_dual_franka_task(args.task_id).instruction,
            "vla_instruction": vla_instruction if task_description is not None else get_dual_franka_task(args.task_id).vla_instruction,
        },
        "vla": lambda rpc: {"model": Pi05VLAClient(rpc, embodiment="dual_franka")},
        "sam3": lambda rpc: {"sam3_client": Sam3Client(rpc)},
    }

    owned_daemons: dict[str, ProcessDaemon] = {}
    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    for component, starter in starters.items():
        if component not in selected:
            continue
        if component == "vla" and not needs_vla:
            continue
        if component == "sam3" and not needs_sam3:
            continue
        pending[component] = try_spawn_server(owned_daemons, dashboard_events, component, starter)

    runtime_kwargs: dict[str, Any] = {}
    wait_order = ("env", "sam3", "vla")
    for component in (name for name in wait_order if name in pending):
        daemon, rpc = pending[component]
        component_kwargs = try_wait_server(owned_daemons, dashboard_events, component, rpc, daemon, 300.0, post_fn=partial(connectors[component], rpc))
        runtime_kwargs.update(component_kwargs)

    if "vla" in selected and not needs_vla:
        dashboard_events.emit(RuntimeStatusEvent("vla", "ready"))
        runtime_kwargs["model"] = None
    if "sam3" in selected and not needs_sam3:
        dashboard_events.emit(RuntimeStatusEvent("sam3", "ready"))
        runtime_kwargs["sam3_client"] = None

    if args._flash_options is not None:
        runtime_kwargs["flash_options"] = args._flash_options
    return list(owned_daemons.values()), runtime_kwargs
