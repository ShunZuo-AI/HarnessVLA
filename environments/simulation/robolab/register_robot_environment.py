# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robolab 接入，提供机器人注册描述、任务参数、提示词、运行服务与结果收尾钩子。"""

from __future__ import annotations
import argparse
import os
import re
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any
from environments.simulation.robolab.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from harnessvla.action_models.am_runtime import add_am_args, select_am
from harnessvla.dashboard.dashboard_configuration import DashboardSpec
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.environment_runtime.manage_robot_services import try_spawn_server, try_wait_server
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.evaluation import RunFinalizationContext, write_json_atomic
from harnessvla.memory import MemoryManager
from harnessvla.memory.download_robot_memory import cache_robot_memory_dataset
from harnessvla.utils.manage_background_processes import ProcessDaemon, pick_free_port
from harnessvla.utils.project_paths_and_devices import add_cuda_device_arg, get_memory_dir, get_repo_root, resolve_cuda_device
from harnessvla.utils.rpc import make_rpc_client
from harnessvla.utils.rpc.http_rpc import HttpRpcClient

robolab_dashboard_spec: DashboardSpec = {
    "task": {
        "command": "/harnessvla-task",
        "usage": "/harnessvla-task <task> <seed>",
        "fields": ({"name": "task", "suggestions": ("BananaInBowlTask",)}, {"name": "seed", "kind": "integer", "minimum": 0}),
        "display": "{task} / seed {seed}",
        "output_slug": "{task}_s{seed}",
    },
    "runtime_components": ({"name": "env", "label": "ENV", "scope": "unique"}, {"name": "vla", "label": "VLA", "scope": "shared"}),
    "primitives": ("view_env_state", "pi05_act", "execute_action"),
}


def get_robot_spec() -> RobotSpec:
    """将 RoboLab 注册为仿真机器人。"""
    return RobotSpec(
        name="robolab",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=add_robot_arguments,
        parse_config=parse_run_config,
        init_runtime=initialize_robot_runtime,
        prepare_memory=_prepare_memory,
        validate_args=_validate_args,
        resolve_dashboard=_resolve_dashboard,
        finalize_run=finalize_run,
    )


def _resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    """只公开当前会话启用的组件和工具。"""
    if args.policy_backend == "pi05":
        return robolab_dashboard_spec
    return {
        **robolab_dashboard_spec,
        "runtime_components": tuple(component for component in robolab_dashboard_spec["runtime_components"] if component["name"] != "vla"),
        "primitives": tuple(name for name in robolab_dashboard_spec["primitives"] if name != "pi05_act"),
    }


def finalize_run(context: RunFinalizationContext) -> Path:
    """分别记录基准原生成功和规划器结束状态。"""
    native_success = context.environment_metrics.get("success")
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            "task": context.task_desc["task"],
            "seed": context.task_desc["seed"],
            "success": native_success,
            "environment_result_available": native_success is not None,
            "agent_error_present": context.agent_error is not None,
            "elapsed_s": round(context.elapsed_s, 1),
            "planner": {"backend": context.planner, "model": context.model},
        },
    )


def get_toolkit(*, runtime_kwargs: dict[str, Any], dashboard_events: DashboardEventSink, config: RunConfig):
    """为单次回合创建 RoboLab 工具集。"""
    from environments.simulation.robolab.planner_tools.planner_tool_registration import RoboLabToolkit

    return RoboLabToolkit(
        **runtime_kwargs, dashboard_events=dashboard_events, memory=MemoryManager(config.prompt_vars["memory_dir"]), output_dir=config.output_dir
    )


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    task = parser.add_argument_group("Task and scene")
    task.add_argument("--task", required=not use_dashboard, help="RoboLab benchmark task class")
    task.add_argument("--seed", type=int, default=0)

    services = parser.add_argument_group("Environment services and devices")
    services.add_argument("--sim-python", default=sys.executable, help="Python with Isaac Lab and an external RoboLab source checkout installed")
    services.add_argument(
        "--device", default="cuda:0", help="Isaac Lab device in the visible CUDA namespace; explicit service GPU selection uses cuda:0 within its mask"
    )
    add_cuda_device_arg(services)
    services.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local RoboLab environment. Defaults to --cuda-device, then the service environment/default.",
    )
    services.add_argument("--env-endpoint", default=None)

    policy = parser.add_argument_group("Action policy")
    policy.add_argument("--policy-backend", choices=("pi05", "none"), default="pi05", help="Use Pi0.5 or native direct actions only")

    add_am_args(parser, platform="robolab")


def parse_run_config(args: argparse.Namespace) -> RunConfig:
    if not args.task or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.task):
        raise ValueError("--task must be a RoboLab benchmark task class name")
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = get_repo_root() / "logs" / f"{timestamp}_robolab_{args.task}_s{args.seed}"
    memory_dir = Path(args.memory_dir).expanduser().resolve() if getattr(args, "memory_dir", None) else get_memory_dir("robolab")
    return RunConfig(
        recipe_tag=f"{args.task}_s{args.seed}",
        output_dir=Path(output_dir),
        prompt_vars={"task": args.task, "seed": args.seed, "policy_backend": args.policy_backend, "memory_dir": str(memory_dir), "output_dir": str(output_dir)},
        task_desc={"task": args.task, "seed": args.seed},
        enable_direct_action=True,
    )


def _validate_args(args: argparse.Namespace) -> None:
    if args.policy_backend == "none":
        for field in ("am_endpoint", "am_checkpoint", "am_python", "am_root", "am_cuda_device", "pi05_repo_id", "pi05_norm_stats_path"):
            if getattr(args, field, None) is not None:
                raise ValueError(f"--{field.replace('_', '-')} requires --policy-backend pi05")
        return
    am = select_am(args, "robolab")
    if not am.endpoint and not am.checkpoint:
        raise ValueError("Pi0.5 requires --am-checkpoint or PI05_CHECKPOINT_PATH")


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    """默认读取本地记忆，可显式同步远程记忆库。"""
    if getattr(args, "memory_repo", None) is not None:
        root = cache_robot_memory_dataset(args.memory_repo, "robolab")
        config.prompt_vars["memory_dir"] = str(root)
        args.memory_dir = str(root)
        return
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)


def process_env(args: argparse.Namespace) -> dict[str, str]:
    paths = [str(get_repo_root())]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    result = {"PYTHONPATH": os.pathsep.join(paths), "OMNI_KIT_ACCEPT_EULA": "Y", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    device = resolve_cuda_device(args, "env")
    if device is not None:
        result["CUDA_VISIBLE_DEVICES"] = str(device)
    return result


def spawn_env(args: argparse.Namespace, output_dir: Path):
    if args.env_endpoint:
        return None, make_rpc_client(args.env_endpoint)
    sim_python = Path(os.path.abspath(Path(args.sim_python).expanduser()))
    if not sim_python.is_file():
        raise FileNotFoundError(f"RoboLab simulator Python not found: {sim_python}")
    env_overrides = process_env(args)
    device = args.device
    if resolve_cuda_device(args, "env") is not None and device.startswith("cuda"):
        device = "cuda:0"
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="env_server",
        cmd=[
            str(sim_python),
            str(get_repo_root() / "environments" / "simulation" / "robolab" / "robot_connection_and_control" / "robot_command_server.py"),
            "--task",
            args.task,
            "--seed",
            str(args.seed),
            "--device",
            device,
            "--output-dir",
            str(output_dir / "native"),
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        env_overrides=env_overrides,
        log_path=str(output_dir / "env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def spawn_vla(args: argparse.Namespace, output_dir: Path):
    am = select_am(args, "robolab")
    if am.endpoint:
        return None, make_rpc_client(am.endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(
        [
            "-m",
            "harnessvla.action_models.pi05_vla_server",
            "--embodiment",
            "robolab",
            "--model-path",
            am.checkpoint,
            *am.model_arguments,
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        output_dir,
        name="vla_server",
        env_overrides={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    )
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def initialize_robot_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink, components: set[str] | None
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    from environments.simulation.robolab.robot_connection_and_control.robot_command_client import RoboLabEnvClient
    from harnessvla.action_models.pi05_vla_client import Pi05VLAClient

    selected = ({"env", "vla"} if args.policy_backend == "pi05" else {"env"}) if components is None else set(components)
    if selected - {"env", "vla"}:
        raise ValueError(f"unknown RoboLab runtime components: {sorted(selected - {'env', 'vla'})}")
    if "vla" in selected and args.policy_backend == "none":
        raise ValueError("Pi0.5 is disabled")
    starters = {"env": spawn_env, "vla": spawn_vla}
    pending = {}
    owned: dict[str, ProcessDaemon] = {}
    for name in ("env", "vla"):
        if name not in selected:
            continue
        pending[name] = try_spawn_server(owned, dashboard_events, name, lambda name=name: starters[name](args, output_dir))
    runtime: dict[str, Any] = {"model": None}
    for name in ("env", "vla"):
        if name not in pending:
            continue
        daemon, rpc_client = pending[name]
        if name == "env":
            post = partial(RoboLabEnvClient, rpc_client, expected_meta={"task": args.task, "seed": args.seed})
        else:
            post = partial(Pi05VLAClient, rpc_client, embodiment="robolab")
        connected = try_wait_server(owned, dashboard_events, name, rpc_client, daemon, 900.0 if name == "env" else 1800.0, post_fn=post)
        runtime["env" if name == "env" else "model"] = connected
    return list(owned.values()), runtime
