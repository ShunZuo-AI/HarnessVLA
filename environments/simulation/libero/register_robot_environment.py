# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，提供机器人注册描述、任务参数、提示词、运行服务与结果收尾钩子。"""

from __future__ import annotations
import argparse
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from environments.simulation.libero.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from environments.simulation.libero.robot_tasks.select_task_suite import libero_suite_names, resolve_libero_type
from harnessvla.action_models.am_runtime import WAM_BACKENDS, AMConfig, add_am_args, select_am, start_wam_service
from harnessvla.dashboard.dashboard_configuration import DashboardSpec
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.environment_runtime.manage_robot_services import try_spawn_server, try_wait_server
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.memory import MemoryManager
from harnessvla.utils.manage_background_processes import ProcessDaemon, pick_free_port
from harnessvla.utils.project_paths_and_devices import add_cuda_device_arg, cuda_device_arguments, get_memory_dir, get_repo_root, resolve_cuda_device
from harnessvla.utils.rpc import make_rpc_client
from harnessvla.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from harnessvla.utils.rpc import RpcClient


flash_suites = frozenset({
    "libero_10_swap",
    "libero_10_task",
    "libero_goal_swap",
    "libero_goal_task",
    "libero_object_task",
    "libero_object_swap",
    "libero_spatial_swap",
    "libero_spatial_task",
})


def _resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    """按选定动作模型生成 Dashboard 配置。"""
    kind = "wam" if getattr(args, "am_backend", None) in WAM_BACKENDS else "vla"
    return {
        "task": {
            "command": "/harnessvla-task",
            "usage": "/harnessvla-task <suite> <task> <seed>",
            "fields": (
                {"name": "suite", "suggestions": libero_suite_names},
                {"name": "task", "kind": "integer", "minimum": 0},
                {"name": "seed", "kind": "integer", "minimum": 0},
            ),
            "display": "{suite} / task {task} / seed {seed}",
            "output_slug": "{suite}_t{task}_s{seed}",
        },
        "runtime_components": (
            {"name": "env", "label": "ENV", "scope": "unique"},
            {"name": kind, "label": kind.upper(), "scope": "shared"},
            {"name": "sam3", "label": "SAM3", "scope": "shared"},
            {"name": "molmo", "label": "Molmo", "scope": "shared", **({} if getattr(args, "geometry", False) else {"planners": ("flash",)})},
        ),
        "primitives": ("move_to", "pi0_pick", "pi0_doubled", "wam_act", "release", "set_gripper", "rotate_wrist", "rotate_pitch", "move_pose"),
    }


flywheel_config = {
    "observation_format": "libero.observation",
    "layouts": {
        "libero.action": {
            "state": {"dataset_key": "state", "fields": ({"path": ("states",), "shape": (8,)},)},
            "action": {"dataset_key": "actions", "fields": ({"path": (), "shape": (7,)},)},
        }
    },
    "images": {"image": {"path": ("main_images",), "shape": (256, 256, 3)}, "wrist_image": {"path": ("wrist_images",), "shape": (256, 256, 3)}},
    "result_format": "libero.step_result",
    "success": {"field": "terminated", "truncated": "truncated"},
    "fps": 20,
}


def run_saved_plan(toolkit, cell_tag: str, note) -> dict:
    """回放指定任务的 Flash 计划。"""
    from environments.simulation.libero.recorded_task_replay import run_flash

    return run_flash(toolkit, cell_tag, note)


def get_robot_spec() -> RobotSpec:
    """返回 LIBERO 标识、提示词和运行钩子。"""
    from environments.simulation.libero.robot_tasks.prepare_task_memory import prepare_memory, validate_options

    return RobotSpec(
        name="libero",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=add_robot_arguments,
        parse_config=parse_run_config,
        init_runtime=initialize_robot_runtime,
        resolve_dashboard=_resolve_dashboard,
        flywheel=flywheel_config,
        supports_exploration=True,
        run_flash=run_saved_plan,
        validate_args=validate_options,
        prepare_memory=prepare_memory,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
):
    """创建当前会话的 LIBERO 工具集。"""
    from environments.simulation.libero.planner_tools.planner_tool_registration import LiberoToolkit

    explore = mode == "exploration"
    memory = MemoryManager(
        root=config.prompt_vars.get("memory_dir") or get_memory_dir("libero"),
        memory_access="inbox_write" if explore else "read_only",
        inbox_cell_tag=config.recipe_tag if explore else None,
    )
    primitive_kwargs = dict(runtime_kwargs)
    geometry_grounder = primitive_kwargs.pop("geometry_grounder", None)
    return LiberoToolkit(
        runtime_kwargs=primitive_kwargs,
        generic_tools=config.prompt_vars.get("generic_tools", False),
        geometry_grounder=geometry_grounder,
        dashboard_events=dashboard_events,
        memory=memory,
        enable_direct_action=config.enable_direct_action,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        policy_kind=config.task_desc.get("policy_kind", "vla"),
    )


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    """向公共解析器注册 LIBERO 命令行参数。"""
    from environments.simulation.libero.robot_tasks.prepare_task_memory import memory_versions

    required = not use_dashboard

    task = parser.add_argument_group("Task and scene")
    task.add_argument("--max-episode-steps", type=int, default=10000)
    task.add_argument("--libero-type", default=None, choices=["standard", "pro", "plus"], help="LIBERO variant (auto-routed from suite suffix if not set).")
    task.add_argument("--suite", default=None, required=required, help="e.g. libero_object_task, libero_spatial_swap")
    task.add_argument("--task", type=int, default=None, required=required)
    task.add_argument("--seed", type=int, default=0)

    services = parser.add_argument_group("Environment services and devices")
    add_cuda_device_arg(services)
    services.add_argument(
        "--env-endpoint",
        default=None,
        help="[protocol://]host:port of an existing env_server (protocol=http|socket, defaults to http). If unset, a local env_server is spawned.",
    )
    services.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local LIBERO environment; may share GPUs with other services. Defaults to --cuda-device, then the service default.",
    )

    tools = parser.add_argument_group("Tools and observations")
    tools.add_argument(
        "--enable-direct-action", action="store_true", help="Expose execute_action for one native environment action alongside existing primitives."
    )
    tools.add_argument(
        "--rgbd-tools",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replace LIBERO's back_project and segment with the generic RGB-D tools. Defaults to disabled.",
    )
    tools.add_argument(
        "--geometry",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable local geometry alongside generic back_project and segment; implies --rgbd-tools. Defaults to disabled.",
    )
    tools.add_argument(
        "--molmo-endpoint",
        default=None,
        help="[protocol://]host:port of an existing Molmo server (protocol=http|socket, defaults to http). Required by --planner flash or --geometry.",
    )
    tools.add_argument(
        "--sam3-endpoint",
        default=None,
        help="[protocol://]host:port of an existing SAM3 server (protocol=http|socket, defaults to http). If unset, a local SAM3 server is spawned.",
    )
    tools.add_argument(
        "--sam3-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local SAM3 service; may share GPUs with other services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )

    exploration = parser.add_argument_group("Environment memory and exploration")
    exploration.add_argument(
        "--memory-version",
        choices=memory_versions,
        default="auto",
        help="HF memory: auto selects by model; explicit versions override. Effort describes memory generation only.",
    )
    exploration.add_argument(
        "--auto-merge-memory", action=argparse.BooleanOptionalAction, default=True, help="Merge exploration output into layered memory (default: enabled)."
    )
    exploration.add_argument("--explore-attempts-per-session", type=int, default=5, help="Attempts per exploration session (default: 5; 0 disables limit).")
    exploration.add_argument("--explore-sessions", type=int, default=3, help="Independent planner sessions per exploration run (default: 3).")

    add_am_args(parser, platform="libero")


def validate_task_selection(args: argparse.Namespace) -> None:
    """检查任务集和任务编号是否已确定。"""
    if not args.suite:
        raise ValueError("--suite is required")
    if args.task is None:
        raise ValueError("--task is required")


def validate_policy_mode(args: argparse.Namespace, wam: AMConfig | None) -> None:
    """检查动作模型与评测、探索和记忆模式是否兼容。"""
    planner = getattr(args, "planner", None)
    if wam is None:
        return
    if planner == "flash" or getattr(args, "explore", False):
        raise ValueError("WAM supports evaluation without Flash Mode only")
    if args.libero_type not in ("standard", "pro"):
        raise ValueError("WAM supports standard and pro environments only")
    if getattr(args, "memory_profile", None) == "hf":
        raise ValueError("WAM requires --memory-profile local; no compatible HF corpus is configured")


def validate_perception_mode(args: argparse.Namespace) -> None:
    """检查 Flash 和几何定位所需的视觉服务配置。"""
    planner = getattr(args, "planner", None)
    if planner == "flash":
        if getattr(args, "explore", False):
            raise ValueError("Flash Mode is evaluation-only; remove --explore")
        if args.suite not in flash_suites:
            supported = ", ".join(sorted(flash_suites))
            raise ValueError(f"--planner flash does not support --suite {args.suite!r}; supported suites: {supported}")
        if args.molmo_endpoint is None:
            raise ValueError("--planner flash requires --molmo-endpoint")
    elif getattr(args, "geometry", False):
        if args.molmo_endpoint is None:
            raise ValueError("--geometry requires --molmo-endpoint")
    elif args.molmo_endpoint is not None:
        raise ValueError("--molmo-endpoint requires --planner flash or --geometry")


def validate_local_corpus(memory_dir: Path, planner: str | None, recipe_tag: str) -> None:
    """确认本地评测需要的记忆或回放资源完整。"""
    if planner == "flash":
        from environments.simulation.libero.robot_tasks.prepare_task_memory import replay_directory

        replay_root = replay_directory(memory_dir)
        plan_name = recipe_tag.rsplit("_s", 1)[0]
        has_local_memory = all((replay_root / f"{plan_name}_{suffix}.json").is_file() for suffix in ("plan", "anchors"))
        if not has_local_memory:
            raise ValueError(f"no complete Flash plan for {plan_name} under {replay_root}; both plan and anchors files are required")
    else:
        has_local_memory = (memory_dir / "MEMORY.md").is_file() or any(
            path.is_file() for scope in ("global", "task-family", "task-specific") for path in (memory_dir / scope).rglob("*")
        )
    if not has_local_memory:
        raise ValueError(f"local memory corpus not found at {memory_dir}; run exploration first or use --memory-profile hf")


def prepare_memory_directory(args: argparse.Namespace, wam: AMConfig | None, recipe_tag: str) -> Path:
    """解析记忆模式和目录，并校验本地评测资源。"""
    planner = getattr(args, "planner", None)
    explore = bool(getattr(args, "explore", False))
    requested_profile = getattr(args, "memory_profile", None)
    if explore and requested_profile == "hf":
        raise ValueError("--explore cannot be used with --memory-profile hf")
    if explore and args.explore_sessions <= 0:
        raise ValueError("--explore-sessions must be greater than 0")
    memory_profile = requested_profile or ("local" if explore or wam is not None else "hf")
    if memory_profile == "hf" and args.memory_dir is not None:
        raise ValueError("--memory-dir requires --memory-profile local or --explore")
    args.memory_profile = memory_profile
    default_memory_dir = get_memory_dir("libero")
    if wam is not None:
        default_memory_dir /= wam.backend
    memory_dir = Path(args.memory_dir).expanduser().resolve() if args.memory_dir else default_memory_dir
    if not explore and memory_profile == "local" and wam is None:
        validate_local_corpus(memory_dir, planner, recipe_tag)
    return memory_dir


def parse_run_config(args: argparse.Namespace) -> RunConfig:
    """校验最终参数并生成单次运行配置。"""
    validate_task_selection(args)
    args.libero_type = resolve_libero_type(args.suite, args.libero_type)
    am = select_am(args, "libero")
    wam = am if am.is_wam else None
    policy_kind = "wam" if wam else "vla"
    policy_backend = wam.backend if wam else (args.am_backend or "pi05")
    validate_policy_mode(args, wam)
    validate_perception_mode(args)

    recipe_tag = f"{args.suite.replace('libero_', '')}_t{args.task}_s{args.seed}"
    explore = bool(getattr(args, "explore", False))
    memory_dir = prepare_memory_directory(args, wam, recipe_tag)
    memory_profile = args.memory_profile
    prompt_vars = {
        "generic_tools": bool(getattr(args, "rgbd_tools", False) or getattr(args, "geometry", False)),
        "geometry": getattr(args, "geometry", False),
        "policy_backend": policy_backend,
        "policy_kind": policy_kind,
        "suite": args.suite,
        "task": args.task,
        "seed": args.seed,
        "recipe_tag": recipe_tag,
        "mode": "explore" if explore else "eval",
        "enable_direct_action": getattr(args, "enable_direct_action", False),
        "memory_profile": memory_profile,
        "reference_tag": f"{args.suite.replace('libero_', '')}_t{args.task}_s0",
        "session_number": 1,
        "session_max": max(1, args.explore_sessions) if explore else 1,
    }
    prompt_vars["memory_dir"] = str(memory_dir)
    # 每个任务使用独立收件箱，避免并行探索互相覆盖。
    prompt_vars["memory_inbox"] = str(memory_dir / "_internal" / "inbox" / recipe_tag)

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = get_repo_root() / "logs" / f"{timestamp}_{args.suite}_t{args.task}_s{args.seed}"
    output_dir = Path(output_dir)

    return RunConfig(
        enable_direct_action=getattr(args, "enable_direct_action", False),
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars=prompt_vars,
        task_desc={"suite": args.suite, "task": args.task, "seed": args.seed, "policy_kind": policy_kind, "policy_backend": policy_backend},
    )


def start_policy_server(args: argparse.Namespace, output_dir: Path) -> tuple[ProcessDaemon | None, RpcClient]:
    """连接 Pi0.5 或启动共享模型服务。"""
    am = select_am(args, "libero")
    if am.endpoint:
        return None, make_rpc_client(am.endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(
        [
            "-m",
            "harnessvla.action_models.pi05_vla_server",
            "--embodiment",
            "libero",
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *(["--model-path", am.checkpoint] if am.checkpoint else []),
            *am.model_arguments,
        ],
        output_dir,
        name="vla_server",
    )
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def make_model_client(rpc: RpcClient, wam: AMConfig | None) -> Any:
    """绑定平台客户端，动作执行前校验服务契约。"""
    if wam is not None:
        from environments.simulation.libero.action_models.wam_client import LiberoWAMClient

        try:
            client = LiberoWAMClient(rpc)
            client.validate_libero()
        except Exception:
            rpc.close()
            raise
        return client
    from harnessvla.action_models.pi05_vla_client import Pi05VLAClient

    return Pi05VLAClient(rpc, embodiment="libero")


def start_environment_server(args: argparse.Namespace, output_dir: Path) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)

    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "env")
    daemon = ProcessDaemon(
        name="env_server",
        cmd=[
            sys.executable,
            str(get_repo_root() / "environments" / "simulation" / "libero" / "robot_connection_and_control" / "robot_command_server.py"),
            "--suite",
            args.suite,
            "--task",
            str(args.task),
            "--seed",
            str(args.seed),
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *(["--cuda-device", str(device)] if device is not None else []),
        ],
        env_overrides={
            "LIBERO_TYPE": resolve_libero_type(args.suite, args.libero_type),
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
            "ROBOT_PLATFORM": "LIBERO",
        },
        log_path=str(output_dir / "env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def start_segmentation_server(args: argparse.Namespace, output_dir: Path) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.sam3_endpoint is not None:
        return None, make_rpc_client(args.sam3_endpoint)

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


def connect_molmo_server(args: argparse.Namespace) -> tuple[ProcessDaemon | None, RpcClient]:
    """连接运行在隔离依赖环境中的 Molmo。"""
    if args.molmo_endpoint is None:
        raise ValueError(
            "--planner flash or --geometry requires --molmo-endpoint; Molmo "
            "uses a separate environment because its transformers requirement "
            "conflicts with LIBERO's policy environment"
        )
    return None, make_rpc_client(args.molmo_endpoint)


def molmo_clients(args: argparse.Namespace, rpc: RpcClient) -> dict[str, Any]:
    from harnessvla.visual_perception.molmo_client import MolmoClient

    clients = {}
    if getattr(args, "planner", None) == "flash":
        clients["molmo_client"] = MolmoClient(rpc)
    if getattr(args, "geometry", False):
        from toolkits.geometry.local_point_agent import LocalPointAgent

        clients["geometry_grounder"] = LocalPointAgent(MolmoClient(rpc, point_mode="native"))
    return clients


def initialize_robot_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink, components: set[str] | None
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """启动全部或指定 LIBERO 运行组件。"""
    from environments.simulation.libero.robot_connection_and_control.robot_command_client import LiberoEnvClient
    from harnessvla.visual_perception.sam3_client import Sam3Client

    am = select_am(args, "libero")
    wam = am if am.is_wam else None
    policy_kind = "wam" if wam else "vla"
    starters = {
        "env": lambda: start_environment_server(args, output_dir),
        policy_kind: lambda: start_wam_service(wam, output_dir) if wam else start_policy_server(args, output_dir),
        "sam3": lambda: start_segmentation_server(args, output_dir),
        "molmo": lambda: connect_molmo_server(args),
    }
    connectors = {
        "env": lambda rpc: {
            "env": LiberoEnvClient(rpc, expected_meta={"suite": args.suite, "task": args.task, "seed": args.seed, "max_episode_steps": args.max_episode_steps})
        },
        policy_kind: lambda rpc: {"model": make_model_client(rpc, wam)},
        "sam3": lambda rpc: {"sam3_client": Sam3Client(rpc)},
        "molmo": lambda rpc: molmo_clients(args, rpc),
    }
    selected = set(starters) if components is None else set(components)
    if getattr(args, "planner", None) != "flash" and not getattr(args, "geometry", False):
        selected.discard("molmo")
    unknown = selected.difference(starters)
    if unknown:
        raise ValueError(f"unknown LIBERO runtime components: {sorted(unknown)}")

    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    owned_daemons: dict[str, ProcessDaemon] = {}
    for component, starter in starters.items():
        if component not in selected:
            continue
        pending[component] = try_spawn_server(owned_daemons, dashboard_events, component, starter)

    runtime_kwargs: dict[str, Any] = {}
    wait_order = ("env", "sam3", "molmo", policy_kind)
    for component in (name for name in wait_order if name in pending):
        daemon, rpc = pending[component]
        component_kwargs = try_wait_server(owned_daemons, dashboard_events, component, rpc, daemon, 300.0, post_fn=partial(connectors[component], rpc))
        runtime_kwargs.update(component_kwargs)

    return list(owned_daemons.values()), runtime_kwargs
