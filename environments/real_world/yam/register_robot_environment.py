# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""yam 接入，提供机器人注册描述、任务参数、提示词、运行服务与结果收尾钩子。"""

from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from environments.real_world.yam.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from environments.real_world.yam.robot_connection_and_control.robot_action_and_state_formats import env_runtime_contract, model_spec, vla_runtime_contract
from environments.real_world.yam.robot_tasks.check_task_outcome import finalize_run
from environments.real_world.yam.robot_tasks.robot_task_descriptions import resolve_task_language, task_instructions
from harnessvla.action_models.am_runtime import add_am_args, select_am
from harnessvla.dashboard.dashboard_configuration import DashboardSpec
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.environment_runtime.manage_robot_services import try_wait_server
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.memory import MemoryManager
from harnessvla.utils.project_paths_and_devices import get_memory_dir, get_repo_root
from harnessvla.utils.rpc import make_rpc_client

if TYPE_CHECKING:
    from harnessvla.utils.manage_background_processes import ProcessDaemon


yam_dashboard_spec: DashboardSpec = {
    "external_env": True,
    "operator_commands": {
        **{
            command: "Use the operator terminal: python -m environments.real_world.yam.manual_control.operator_control "
            f"--robot-config <site.yaml> --endpoint <env> --command {command} "
            "--episode-id <current-id> --note <evidence>"
            for command in ("/done", "/success", "/failure", "/abort")
        },
        "/continue": None,
    },
    "task": {
        "command": "/harnessvla-task",
        "usage": "/harnessvla-task <task_id> <seed>",
        "fields": (
            {"name": "task_id", "kind": "integer", "minimum": 0, "choices": tuple(str(key) for key in task_instructions)},
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "YAM task {task_id} / seed {seed}",
        "output_slug": "yam_t{task_id}_s{seed}",
    },
    "runtime_components": ({"name": "env", "label": "ENV", "scope": "unique"}, {"name": "vla", "label": "VLA", "scope": "shared"}),
    "primitives": ("status", "pi05_act", "move_to", "rotate_wrist", "set_gripper", "release"),
}


def get_robot_spec() -> RobotSpec:
    return RobotSpec(
        name="yam",
        resolve_dashboard=lambda args: yam_dashboard_spec,
        supports_exploration=True,
        is_real_robot=True,
        finalize_run=finalize_run,
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=add_robot_arguments,
        parse_config=parse_run_config,
        init_runtime=initialize_robot_runtime,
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
    from environments.real_world.yam.planner_tools.planner_tool_registration import YamToolkit

    explore = mode == "exploration"
    memory = MemoryManager(
        root=config.prompt_vars.get("memory_dir") or get_memory_dir("yam"),
        memory_access="inbox_write" if explore else "read_only",
        inbox_cell_tag=config.recipe_tag if explore else None,
    )
    if config.prompt_vars["task_id"] == 0:
        runtime_kwargs = {key: value for key, value in runtime_kwargs.items() if key != "model"}
    return YamToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        run_output_dir=config.output_dir,
        operator_config_path=config.prompt_vars.get("operator_config_path"),
        dashboard_language=config.prompt_vars.get("dashboard_language", "en"),
    )


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.set_defaults(memory_profile="local")

    exploration = parser.add_argument_group("Environment memory and exploration")
    exploration.add_argument("--explore-attempts-per-session", type=int, default=5)
    exploration.add_argument("--explore-sessions", type=int, default=1)
    exploration.add_argument("--auto-merge-memory", action=argparse.BooleanOptionalAction, default=True)

    add_runtime_args(parser, required=not use_dashboard)


def add_runtime_args(parser: argparse.ArgumentParser, *, required: bool) -> None:
    task = parser.add_argument_group("Task and scene")
    task.add_argument("--task-id", type=int, choices=tuple(task_instructions), required=required, default=None)
    task.add_argument("--task-language", default=None)
    task.add_argument("--seed", type=int, default=0)
    task.add_argument("--max-episode-steps", type=int, default=1000)

    services = parser.add_argument_group("Environment services and devices")
    services.add_argument("--robot-config", help="Local YAM site YAML for Dashboard operator receipts")
    services.add_argument("--env-endpoint", required=required, help="YAM env_server endpoint. Use socket://host:port for pickle TCP.")

    policy = parser.add_argument_group("Action policy")
    policy.add_argument("--without-vla", action="store_true", help="Run primitives-only wiring without starting or connecting a VLA server.")

    add_am_args(parser, platform="yam")


def parse_run_config(args: argparse.Namespace) -> RunConfig:
    select_am(args, "yam")
    if args.task_id is None:
        raise ValueError("--task-id is required")
    instruction = resolve_task_language(args.task_id, args.task_language)
    robot_config = getattr(args, "robot_config", None)
    if robot_config is not None:
        from environments.real_world.yam.robot_connection_and_control.load_robot_settings import load_mapping

        load_mapping(robot_config)
    explore = bool(getattr(args, "explore", False))
    memory_profile = getattr(args, "memory_profile", None) or "local"
    args.memory_profile = memory_profile
    memory_dir_arg = getattr(args, "memory_dir", None)
    memory_dir = Path(memory_dir_arg).expanduser().resolve() if memory_dir_arg else get_memory_dir("yam")
    output_dir = getattr(args, "output_dir", None)
    if output_dir is None:
        run_timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S.%f")
        output_dir = get_repo_root() / "logs" / f"{run_timestamp}_yam_t{args.task_id}_s{args.seed}"
    recipe_tag = f"yam_t{args.task_id}_s{args.seed}_{uuid4().hex[:12]}"
    if getattr(args, "dashboard", False) and args.task_language is not None:
        raise ValueError("Dashboard instructions are selected by task_id; omit --task-language")
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=Path(output_dir),
        prompt_vars={
            "operator_config_path": robot_config,
            "dashboard_language": getattr(args, "dashboard_language", "en"),
            "recipe_tag": recipe_tag,
            "task_id": args.task_id,
            "seed": args.seed,
            "instruction": instruction,
            "mode": "explore" if explore else "eval",
            "vla_enabled": bool(args.task_id != 0 and args.am_endpoint and not args.without_vla),
            "memory_profile": memory_profile,
            "memory_dir": str(memory_dir),
            "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
            "session_number": 1,
            "session_max": max(1, int(getattr(args, "explore_sessions", 1) or 1)),
        },
        task_desc={
            "env": "yam",
            "task_id": args.task_id,
            "requested_seed": args.seed,
            "instruction": instruction,
            "policy_name": model_spec.policy_name,
            "action_layout": model_spec.action_layout,
            "camera_order": list(model_spec.camera_order),
        },
    )


def initialize_robot_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink, components: set[str] | None
) -> tuple[list["ProcessDaemon"], dict[str, Any]]:
    am = select_am(args, "yam")
    del output_dir
    available = {"env", "vla"}
    selected = ({"env", "vla"} if args.am_endpoint else {"env"}) if components is None else set(components)
    if getattr(args, "without_vla", False) or args.task_id == 0:
        selected = set(selected) - {"vla"}
    unknown = selected.difference(available)
    if unknown:
        raise ValueError(f"unknown YAM runtime components: {sorted(unknown)}")
    if "env" in selected and not args.env_endpoint:
        raise ValueError("--env-endpoint is required for YAM; start env_server on the control machine first")
    if "vla" in selected and not args.am_endpoint:
        raise ValueError("--am-endpoint or --without-vla is required for YAM")

    owned_daemons: dict[str, ProcessDaemon] = {}
    primitives_kwargs: dict[str, Any] = {}
    if "env" in selected:
        env_rpc = make_rpc_client(args.env_endpoint)
        primitives_kwargs.update(
            try_wait_server(
                owned_daemons,
                dashboard_events,
                "env",
                env_rpc,
                None,
                5.0 if getattr(args, "dashboard", False) else 300.0,
                post_fn=lambda: build_env_runtime_kwargs(args, env_rpc),
            )
        )
    if "vla" in selected:
        vla_rpc = make_rpc_client(am.endpoint)
        primitives_kwargs.update(
            try_wait_server(owned_daemons, dashboard_events, "vla", vla_rpc, None, 300.0, post_fn=lambda: build_vla_runtime_kwargs(vla_rpc))
        )
    return list(owned_daemons.values()), primitives_kwargs


def build_env_runtime_kwargs(args: argparse.Namespace, env_rpc: Any) -> dict[str, Any]:
    from environments.real_world.yam.robot_connection_and_control.robot_command_client import YamEnvClient

    if getattr(args, "dashboard", False):
        if env_rpc.call("env.is_started", timeout_s=5) is not True:
            raise RuntimeError(
                "YAM is not started. In the operator terminal, use the selected "
                "site config and operator_control --event status to initialize "
                "hardware, then reset_pose and ready before submitting a task."
            )
        language = env_rpc.call("env.get_task_language", timeout_s=5)
        if language != task_instructions[args.task_id]:
            raise ValueError(
                f"YAM task language mismatch. Stop the current run, remove held "
                f"objects, home/shutdown, then start env_server with "
                f"the site config for {args.task_id!r}."
            )

    return {
        "env": YamEnvClient(
            env_rpc, expected_meta=env_runtime_contract(task_id=args.task_id, seed=int(args.seed), max_episode_steps=int(args.max_episode_steps))
        )
    }


def build_vla_runtime_kwargs(vla_rpc: Any) -> dict[str, Any]:
    from harnessvla.action_models.pi05_vla_client import Pi05VLAClient

    expected_meta = vla_runtime_contract()
    actual_meta = vla_rpc.call("vla.get_model_meta", timeout_s=30.0)
    if actual_meta != expected_meta:
        raise RuntimeError(f"YAM VLA metadata mismatch: expected={expected_meta!r} actual={actual_meta!r}. Connect to the Pi0.5 YAM qpos14 VLA server.")
    return {"model": Pi05VLAClient(vla_rpc, embodiment="yam")}
