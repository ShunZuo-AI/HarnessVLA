# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboDojo 接入总入口，参数、任务配置、提示词、服务启动、模型选择和结果保存。"""

from __future__ import annotations
import argparse
import os
import subprocess
import sys
from contextlib import suppress
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from environments.simulation.robodojo.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from harnessvla.action_models.am_runtime import AMConfig, add_am_args, select_am
from harnessvla.dashboard.dashboard_configuration import DashboardSpec
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.environment_runtime.manage_robot_services import stop_owned_daemons, try_spawn_server, try_wait_server
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.evaluation import RunFinalizationContext, write_json_atomic
from harnessvla.memory import MemoryManager
from harnessvla.utils.manage_background_processes import ProcessDaemon, pick_free_port
from harnessvla.utils.project_paths_and_devices import add_cuda_device_arg, cuda_device_arguments, get_memory_dir, get_repo_root, resolve_cuda_device
from harnessvla.utils.rpc import make_rpc_client
from harnessvla.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from harnessvla.action_models.am_client_base import BaseVLAClient
    from harnessvla.utils.rpc import RpcClient


default_task = "put_bottles_into_dustbin"
default_env_cfg = "arx_x5"

robodojo_task_suggestions = ("put_bottles_into_dustbin", "fill_pen_holder", "stack_bowls_random")

ROBODOJO_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/harnessvla-task",
        "usage": "/harnessvla-task <task> <layout>",
        "fields": ({"name": "task", "suggestions": robodojo_task_suggestions}, {"name": "layout", "kind": "integer", "minimum": 0}),
        "display": "{task} / layout {layout}",
        "output_slug": "{task}_l{layout}",
    },
    "runtime_components": (
        {"name": "env", "label": "ENV", "scope": "unique"},
        {"name": "sam3", "label": "SAM3", "scope": "shared"},
        {"name": "vla", "label": "VLA", "scope": "shared"},
    ),
    "frame_channels": (
        {"name": "head", "label": "head camera", "artifact": "cam_head.png"},
        {"name": "wrist_left", "label": "left wrist camera", "artifact": "cam_left_wrist.png"},
        {"name": "wrist_right", "label": "right wrist camera", "artifact": "cam_right_wrist.png"},
    ),
    "primitives": (
        "view_env_state",
        "back_project",
        "segment",
        "render",
        "sample_world_xyz",
        "query_world_map",
        "move_to",
        "rotate_wrist",
        "set_gripper",
        "release",
        "vpp2_act",
        "awomo05_act",
    ),
}


def _runtime_overrides(args: argparse.Namespace) -> dict[str, str]:
    """使用仿真解释器解析打包代码，保留显式路径覆盖。"""
    if args.source_root:
        source = Path(args.source_root).expanduser().resolve()
    else:
        source = Path(
            subprocess.check_output(
                [str(Path(args.sim_python).expanduser()), "-c", "from robodojo_runtime import source_root; print(source_root())"], text=True
            ).strip()
        )
    xpolicy = Path(args.xpolicylab_root).expanduser().resolve() if args.xpolicylab_root else source / "XPolicyLab"
    overrides = {
        "ROBODOJO_SOURCE_ROOT": str(source),
        "ROBODOJO_ROOT": str(source),
        "PYTHONPATH": os.pathsep.join([str(get_repo_root()), str(source), str(xpolicy)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
    }
    if os.environ.get("ROBODOJO_ASSETS_ROOT"):
        overrides["ROBODOJO_ASSETS_ROOT"] = os.environ["ROBODOJO_ASSETS_ROOT"]
    return overrides


flywheel_joint_fields = (("left_arm_joint_state", 6), ("right_arm_joint_state", 6), ("left_ee_joint_state", 1), ("right_ee_joint_state", 1))

flywheel_config = {
    "observation_format": "robodojo.observation",
    "layouts": {
        "robodojo.action.joint": {
            "state": {
                "dataset_key": "observation.state",
                "raw_dtype": "float32",
                "fields": tuple({"path": ("state", name), "shape": (size,)} for name, size in flywheel_joint_fields),
            },
            "action": {
                "dataset_key": "action",
                "raw_dtype": "float32",
                "fields": tuple({"path": (name,), "shape": (size,)} for name, size in flywheel_joint_fields),
            },
        }
    },
    "images": {
        f"observation.images.{name}": {"path": ("vision", camera, "color")}
        for name, camera in (("cam_high", "cam_head"), ("cam_left_wrist", "cam_left_wrist"), ("cam_right_wrist", "cam_right_wrist"))
    },
    "result_format": "robodojo.step_result",
    "success": {"field": "done"},
    "fps": 25,
}


def get_robot_spec() -> RobotSpec:
    """返回 RoboDojo 标识、提示词和运行钩子。"""
    return RobotSpec(
        name="robodojo",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=add_robot_arguments,
        parse_config=parse_run_config,
        init_runtime=initialize_robot_runtime,
        resolve_dashboard=lambda args: ROBODOJO_DASHBOARD_SPEC,
        flywheel=flywheel_config,
        validate_args=_validate_args,
        finalize_run=finalize_run,
        supports_exploration=True,
    )


def finalize_run(context: RunFinalizationContext) -> Path:
    """写入任务标识及以环境判定为准的结果。"""
    record = {
        "task": context.task_desc["task"],
        "layout": context.task_desc["layout"],
        "seed": context.task_desc.get("seed", 0),
        "mode": context.task_desc.get("mode", "dev"),
        "success": context.environment_success,
        "score": context.environment_metrics.get("score"),
        "score_available": context.environment_metrics.get("score") is not None,
        "environment_result_available": context.environment_success is not None,
        "agent_error_present": context.agent_error is not None,
        "elapsed_s": round(context.elapsed_s, 1),
        "planner": {"backend": context.planner, "model": context.model, "reasoning_effort": context.reasoning_effort, "max_turns": context.max_turns},
        "planner_timeout_s": context.planner_timeout_s,
    }
    if "score_error" in context.environment_metrics:
        record["score_error"] = context.environment_metrics["score_error"]
    return write_json_atomic(context.output_dir / "result.json", record)


def _validate_args(args: argparse.Namespace) -> None:
    """启动前拒绝不支持的回放和场景变化探索。"""
    if getattr(args, "planner", None) == "flash":
        raise ValueError("RoboDojo legacy Flash replay is unavailable with the new motion tools")
    if getattr(args, "explore", False) and getattr(args, "random", False):
        raise ValueError("exploration requires a fixed seed/layout; omit --random")
    for name in ("seed", "layout", "explore_attempts_per_session"):
        if getattr(args, name, 0) < 0:
            raise ValueError(f"{name} must be nonnegative")

    backend = getattr(args, "am_backend", "vpp2")
    action_type = "ee" if backend == "vpp2" else "joint"
    if args.env_cfg_type != "arx_x5" or args.action_type not in (None, action_type):
        raise ValueError(f"{backend} requires arx_x5 with {action_type} actions")


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 5,
    state_output_dir: Path | str | None = None,
):
    """创建包含公共工具和动作原语的 RoboDojo 工具集。"""
    from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit

    memory = MemoryManager(
        root=config.prompt_vars.get("memory_dir") or get_memory_dir("robodojo"),
        memory_access="inbox_write" if mode == "exploration" else "read_only",
        inbox_cell_tag=config.recipe_tag if mode == "exploration" else None,
    )
    if config.prompt_vars.get("mode") == "eval-fair":
        from environments.simulation.robodojo.recorded_task_replay.execute_replay_plan import load_plan

        load_plan(memory.root, config.prompt_vars["task"])
    return RoboDojoToolkit(
        primitives_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        eval_fair=config.prompt_vars.get("mode") == "eval-fair",
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
    )


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    required = not use_dashboard

    task = parser.add_argument_group("Task and scene")
    task.add_argument("--task", default=default_task, required=required, help="RoboDojo task name, e.g. put_bottles_into_dustbin")
    task.add_argument("--seed", type=int, default=0, help="Official layout group (Eval_Layout seed directory)")
    task.add_argument("--layout", type=int, default=0, help="Layout index within the selected seed group")
    task.add_argument("--max-episode-steps", type=int, default=700)
    task.add_argument("--random", action="store_true", help="Sample a fresh random scene per episode (ignores --layout)")

    services = parser.add_argument_group("Environment services and devices")
    add_cuda_device_arg(services)
    services.add_argument("--source-root", default=None, help="Override the source tree shipped by rlinf-robodojo-runtime")
    services.add_argument("--sim-python", default=sys.executable, help="Python executable with Isaac Sim and RoboDojo installed")
    services.add_argument("--env-cfg-type", default=default_env_cfg, help="RoboDojo env config (arx_x5)")
    services.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local RoboDojo environment; may share GPUs with other services. Defaults to --cuda-device, then the service default.",
    )
    services.add_argument("--env-endpoint", default=None, help="[protocol://]host:port of an existing env_server")

    policy = parser.add_argument_group("Action policy")
    policy.add_argument("--xpolicylab-root", default=None, help="XPolicyLab checkout (default: SOURCE_ROOT/XPolicyLab)")
    policy.add_argument(
        "--action-type",
        choices=["joint", "ee"],
        default=None,
        help="Policy action representation (VPP2: ee; Awomo05: joint); defaults to the selected model's representation",
    )

    tools = parser.add_argument_group("Tools and observations")
    tools.add_argument(
        "--sam3-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local SAM3 service; may share GPUs with other services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )
    tools.add_argument("--sam3-endpoint", default=None, help="[protocol://]host:port of an existing SAM3 server")

    exploration = parser.add_argument_group("Environment memory and exploration")
    exploration.add_argument(
        "--explore-attempts-per-session", type=int, default=5, help="Exploration attempts including the initial episode; 0 disables this limit"
    )
    exploration.add_argument("--explore-sessions", type=int, default=3)
    exploration.add_argument("--auto-merge-memory", action=argparse.BooleanOptionalAction, default=True)

    add_am_args(parser, platform="robodojo")


def parse_run_config(args: argparse.Namespace) -> RunConfig:
    am = select_am(args, "robodojo")
    from environments.simulation.robodojo.robot_tasks import robot_task_definitions as robodojo_tasks

    source_root = getattr(args, "source_root", None)
    error = robodojo_tasks.validate_task(args.task, source_root)
    if error:
        raise ValueError(error)
    eval_fair = getattr(args, "planner", None) == "flash"
    summary = {} if eval_fair else robodojo_tasks.task_summary(args.task, source_root)
    seed = getattr(args, "seed", 0)
    explore = bool(getattr(args, "explore", False))
    recipe_tag = f"{args.task}_s{seed}_l{args.layout}"
    if getattr(args, "random", False):
        recipe_tag = f"{args.task}_random"
    memory_arg = getattr(args, "memory_dir", None)
    memory_dir = Path(memory_arg).expanduser().resolve() if memory_arg else get_memory_dir("robodojo")
    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = get_repo_root() / "logs" / f"{timestamp}_robodojo_{recipe_tag}"
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=Path(output_dir),
        prompt_vars={
            "task": args.task,
            "layout": args.layout,
            "seed": seed,
            "env_cfg_type": args.env_cfg_type,
            "recipe_tag": recipe_tag,
            "reference_tag": f"{args.task}_s0_l0",
            "task_summary": summary,
            "memory_dir": str(memory_dir),
            "vla_backend": am.backend,
            "mode": "explore" if explore else "eval-fair" if eval_fair else "dev",
            **(
                {
                    "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
                    "session_number": 1,
                    "session_max": getattr(args, "explore_sessions", 3),
                    "explore_attempts_per_session": getattr(args, "explore_attempts_per_session", 5),
                }
                if explore
                else {}
            ),
        },
        task_desc={"task": args.task, "layout": args.layout, "seed": seed, **({"mode": "eval-fair"} if eval_fair else {})},
    )


def start_environment_server(args: argparse.Namespace, output_dir: Path) -> tuple["ProcessDaemon | None", RpcClient]:
    """启动或连接 RoboDojo Isaac Sim 环境服务。"""
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)

    sim_python = str(Path(args.sim_python).expanduser())
    if not Path(sim_python).exists():
        raise RuntimeError(f"RoboDojo sim env python not found: {sim_python}; configure --sim-python")

    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "env")
    overrides = _runtime_overrides(args)
    if device is not None:
        overrides["CUDA_VISIBLE_DEVICES"] = str(device)
    daemon = ProcessDaemon(
        name="robodojo_env_server",
        cmd=[
            sim_python,
            "-u",
            str(get_repo_root() / "environments" / "simulation" / "robodojo" / "robot_connection_and_control" / "robot_command_server.py"),
            "--task",
            args.task,
            "--layout",
            str(args.layout),
            "--seed",
            str(getattr(args, "seed", 0)),
            "--env-cfg-type",
            args.env_cfg_type,
            "--num-envs",
            "1",
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--host",
            host,
            "--port",
            str(port),
            "--video-dir",
            str(Path(output_dir) / "videos"),
            "--save-dir",
            str(output_dir),
            "--headless",
            "--enable_cameras",
            "--transport",
            "http",
            "--parent-watch",
            "--kit_args",
            "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
        ]
        + (["--cuda-device", str(device)] if device is not None else [])
        + (["--mode", "eval-fair"] if getattr(args, "planner", None) == "flash" else [])
        + (["--random"] if getattr(args, "random", False) else []),
        env_overrides=overrides,
        log_path=str(Path(output_dir) / "robodojo_env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def start_segmentation_server(args: argparse.Namespace, output_dir: Path) -> tuple["ProcessDaemon | None", RpcClient]:
    """启动或连接通用 SAM3 服务。"""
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
        ]
        + cuda_device_arguments(args, "sam3"),
        log_path=str(Path(output_dir) / "sam3_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def spawn_model_server(args: argparse.Namespace, output_dir: Path, *, rpc_options: dict[str, Any]) -> tuple["ProcessDaemon | None", RpcClient]:
    """按公共部署配置启动或复用所选模型。"""
    am = select_am(args, "robodojo")
    if am.endpoint is not None:
        return None, make_rpc_client(am.endpoint, **rpc_options)
    host, port = "127.0.0.1", pick_free_port()
    module = "harnessvla.action_models.pi05_vla_server" if am.backend == "pi05" else f"environments.simulation.robodojo.action_models.{am.backend}_server"
    model_options = ["--embodiment", "robodojo", "--transport", "socket", *am.model_arguments] if am.backend == "pi05" else []
    daemon = am.spawn_worker(
        ["-u", "-m", module, "--model-path", am.checkpoint, "--host", host, "--port", str(port), "--parent-watch", *model_options],
        output_dir,
        name=f"robodojo_{am.backend}_server",
    )
    try:
        rpc_client = make_rpc_client(f"socket://{host}:{port}", **rpc_options)
    except BaseException:
        daemon.stop()
        raise
    return daemon, rpc_client


def _policy_client_type(backend: str) -> type[BaseVLAClient]:
    """只加载所选模型的轻量 RPC 客户端，不在主进程加载模型。"""
    if backend == "awomo05":
        from environments.simulation.robodojo.action_models.awomo05_client import Awomo05Client

        return Awomo05Client
    if backend == "vpp2":
        from environments.simulation.robodojo.action_models.vpp2_client import VPP2Client

        return VPP2Client
    if backend == "pi05":
        from environments.simulation.robodojo.action_models.pi05_client import RoboDojoPi05Client

        return RoboDojoPi05Client
    raise ValueError(f"unknown RoboDojo VLA backend: {backend}")


def validate_local_policy_checkpoint(action_model: AMConfig) -> None:
    """启动任何服务前校验本地权重；外部模型服务不读取本地文件。"""
    if action_model.backend == "pi05":
        if not action_model.checkpoint:
            raise ValueError("Pi0.5 requires --am-checkpoint or PI05_CHECKPOINT_PATH")
        weights_path = Path(action_model.checkpoint) / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"Pi0.5 weights missing: {weights_path}")
        return
    if action_model.backend == "awomo05":
        from environments.simulation.robodojo.action_models.awomo05_server import model_paths
    else:
        from environments.simulation.robodojo.action_models.vpp2_server import model_paths

    model_paths(action_model.checkpoint)


def initialize_robot_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink, components: set[str] | None
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """选择模型、启动所需服务并等待连接；失败时释放本次拥有的资源。"""
    _validate_args(args)
    from environments.simulation.robodojo.robot_connection_and_control.robot_command_client import RoboDojoEnvClient
    from harnessvla.visual_perception.sam3_client import Sam3Client

    am = select_am(args, "robodojo")
    device = resolve_cuda_device(args, "env")
    policy_client_type = _policy_client_type(am.backend)
    rpc_options = {"enable_sessions": True} if am.backend == "awomo05" else {}
    record_vpp2_history = am.backend == "vpp2"
    starters = {
        "env": lambda: start_environment_server(args, output_dir),
        "vla": lambda: spawn_model_server(args, output_dir, rpc_options=rpc_options),
        "sam3": lambda: start_segmentation_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env": RoboDojoEnvClient(
                rpc,
                record_vpp2_history=record_vpp2_history,
                expected_meta={
                    "action_protocol_version": 1,
                    "task": args.task,
                    "layout": args.layout,
                    "seed": getattr(args, "seed", 0),
                    "env_cfg_type": args.env_cfg_type,
                    "device_id": device if device is not None else 0,
                    "num_envs": 1,
                    "max_episode_steps": args.max_episode_steps,
                    "random": getattr(args, "random", False),
                    **({"mode": "eval-fair"} if getattr(args, "planner", None) == "flash" else {}),
                },
            )
        },
        "vla": lambda rpc: {"vla_client": policy_client_type(rpc)},
        "sam3": lambda rpc: {"sam3_client": Sam3Client(rpc)},
    }
    timeouts = {"env": 900.0, "sam3": 300.0, "vla": 1800.0}
    wait_order = ("env", "sam3", "vla")
    selected = set(starters) if components is None else set(components)
    unknown = selected.difference(starters)
    if unknown:
        raise ValueError(f"unknown RoboDojo runtime components: {sorted(unknown)}")
    if "vla" in selected and am.endpoint is None:
        validate_local_policy_checkpoint(am)

    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    owned_daemons: dict[str, ProcessDaemon] = {}
    try:
        for component, starter in starters.items():
            if component not in selected:
                continue
            pending[component] = try_spawn_server(owned_daemons, dashboard_events, component, starter)

        primitives_kwargs: dict[str, Any] = {}
        for component in (name for name in wait_order if name in pending):
            daemon, rpc = pending[component]
            component_kwargs = try_wait_server(
                owned_daemons, dashboard_events, component, rpc, daemon, timeouts[component], post_fn=partial(connectors[component], rpc)
            )
            primitives_kwargs.update(component_kwargs)
    except BaseException as exc:
        # 普通启动异常由共享函数清理；中断信号需在这里释放已有子进程。
        if not isinstance(exc, Exception):
            stop_owned_daemons(owned_daemons, dashboard_events)
        for _, rpc in pending.values():
            with suppress(Exception):
                rpc.close()
        raise

    primitives_kwargs["task"] = args.task
    primitives_kwargs["vla_backend"] = am.backend
    return list(owned_daemons.values()), primitives_kwargs
