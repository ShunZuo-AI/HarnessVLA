# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""efe 接入，提供机器人注册描述、任务参数、提示词、运行服务与结果收尾钩子。"""

from __future__ import annotations
import argparse
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from environments.simulation.efe.planner_prompts import session_vars
from environments.simulation.efe.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.evaluation import RunFinalizationContext, write_json_atomic
from harnessvla.memory import MemoryManager
from harnessvla.utils.project_paths_and_devices import get_memory_dir, get_repo_root

if TYPE_CHECKING:
    from harnessvla.utils.manage_background_processes import ProcessDaemon


def get_robot_spec() -> RobotSpec:
    """返回 EFE 机器人描述。"""
    return RobotSpec(
        name="efe",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=add_robot_arguments,
        parse_config=parse_run_config,
        init_runtime=initialize_robot_runtime,
        prepare_prompt_vars=_prepare_prompt_vars,
        validate_args=_validate_args,
        prepare_memory=_prepare_memory,
        finalize_run=_finalize_run,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
    **_: Any,
):
    """根据已连接服务创建 EFE 工具集。"""
    from environments.simulation.efe.planner_tools.planner_tool_registration import EfeToolkit

    memory = MemoryManager(
        root=config.prompt_vars["memory_dir"],
        memory_access="inbox_write" if mode == "exploration" else "read_only",
        inbox_cell_tag=config.recipe_tag if mode == "exploration" else None,
    )
    return EfeToolkit(
        client=runtime_kwargs["client"],
        dashboard_events=dashboard_events,
        memory=memory,
        state_output_dir=state_output_dir or config.output_dir,
        enable_skills=config.prompt_vars["skills"],
    )


def _prepare_prompt_vars(args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]) -> dict[str, Any]:
    """报告当前任务实际注册的工具。"""
    from environments.simulation.efe.planner_tools.planner_tool_registration import tool_capabilities

    capabilities = tool_capabilities(runtime_kwargs["client"], enable_skills=config.prompt_vars["skills"])
    capabilities["restricted_shell"] = args.planner == "codex" and args.codex_sandbox != "full-access"
    return capabilities


def add_robot_arguments(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    """注册 EFE 服务和任务参数。"""
    parser.set_defaults(efe_skills=True)

    task = parser.add_argument_group("Task and scene")
    task.add_argument("--instruction-file", type=Path, required=not use_dashboard, help="File holding the task instruction supplied by EFE.")
    task.add_argument(
        "--task-name",
        default=None,
        help=(
            "Task identity for results and artifact names. Default: the instruction file's parent directory, which is the task directory only for local runs."
        ),
    )
    task.add_argument("--efe-trial-timeout-s", type=float, default=None, help="Optional EFE service deadline, including the initial connection wait.")

    services = parser.add_argument_group("Environment services and devices")
    services.add_argument("--workdir", type=Path, default=None, help="Public agent workspace. Default: the current directory.")
    services.add_argument("--efe-base-url", default=None, help="Simulator service URL. Default: probe sim:8000, then localhost:8000.")
    services.add_argument("--efe-connect-timeout-s", type=float, default=3600.0, help="How long to wait for the simulator to answer.")

    tools = parser.add_argument_group("Tools and observations")
    tools.add_argument("--efe-no-skills", dest="efe_skills", action="store_false", help="Register only the raw EFE tools, without high-level skills.")


def _validate_args(args: argparse.Namespace) -> None:
    # 此入口只运行单次评测，直接调用时也拒绝探索模式。
    if args.explore:
        raise ValueError("The EFE CLI runs one evaluation session and does not support --explore")
    if args.memory_repo is not None:
        raise ValueError("--memory-repo is not supported for EFE; use --memory-profile local with --memory-dir, or pass memory_source to HarnessVLAEfeAgent")
    if args.instruction_file is not None and not args.instruction_file.is_file():
        raise ValueError(f"The instruction file does not exist: {args.instruction_file}")
    if not math.isfinite(args.efe_connect_timeout_s) or args.efe_connect_timeout_s <= 0:
        raise ValueError("--efe-connect-timeout-s must be positive")
    trial_timeout_s = args.efe_trial_timeout_s
    if trial_timeout_s is not None and (not math.isfinite(trial_timeout_s) or trial_timeout_s <= 0):
        raise ValueError("--efe-trial-timeout-s must be positive")


def parse_run_config(args: argparse.Namespace) -> RunConfig:
    """根据 EFE 指令生成运行标识和提示词。"""
    if args.instruction_file is None:
        raise ValueError("--instruction-file is required")
    instruction_path = Path(args.instruction_file).expanduser().resolve(strict=True)
    instruction = instruction_path.read_text(encoding="utf-8")
    # 显式传入任务标识，避免上传路径改变任务名称。
    task_name = args.task_name or instruction_path.parent.name or "efe"
    tag = session_vars.recipe_tag(task_name, instruction)
    workdir = Path(args.workdir or Path.cwd()).expanduser().resolve()
    # 规划器创建前绑定任务工作目录；单次 CLI 运行期间保持此设置。
    if not os.environ.get("HARNESSVLA_REPO_ROOT"):
        os.environ["HARNESSVLA_REPO_ROOT"] = str(workdir)
    memory_dir = Path(args.memory_dir).expanduser().resolve() if args.memory_dir is not None else get_memory_dir("efe")
    output_dir = Path(args.output_dir) if args.output_dir is not None else get_repo_root() / "logs" / f"{datetime.now():%Y%m%d-%H:%M:%S}_{tag}"
    prompt_vars = {
        **session_vars.prompt_vars(workdir=workdir, output_dir=output_dir, memory_dir=memory_dir, skills=args.efe_skills),
        "recipe_tag": tag,
        "mode": "eval",
        "task_name": task_name,
        "instruction": instruction,
    }
    return RunConfig(recipe_tag=tag, output_dir=output_dir, prompt_vars=prompt_vars, task_desc={"task": task_name, "instruction": instruction})


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    """创建运行记忆及规划状态目录，不下载资源。"""
    memory_dir = Path(config.prompt_vars["memory_dir"])
    memory_dir.mkdir(parents=True, exist_ok=True)
    if args.planner == "codex":
        codex_home = (config.output_dir / "codex-home").resolve()
        codex_home.mkdir(parents=True, exist_ok=True)
        # Keep Codex credentials and state inside this run's artifacts.
        os.environ["CODEX_HOME"] = str(codex_home)


def _finalize_run(context: RunFinalizationContext) -> Path:
    """通过统一收尾钩子写入 EFE 指标。"""
    return write_json_atomic(
        context.output_dir / "efe-result.json",
        {
            "compatibility": "EFE-compatible / non-official",
            "robot": context.robot_name,
            "task": dict(context.task_desc),
            "planner": context.planner,
            "model": context.model,
            "reasoning_effort": context.reasoning_effort,
            "max_turns": context.max_turns,
            "planner_timeout_s": context.planner_timeout_s,
            "elapsed_s": context.elapsed_s,
            "environment_success": context.environment_success,
            "agent_error": context.agent_error,
            "finish": (dict(context.finish_result) if context.finish_result is not None else None),
            "stats": dict(context.stats),
            "metrics": dict(context.environment_metrics),
        },
    )


def initialize_robot_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink, components: set[str] | None
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """连接现有仿真服务，不启动子进程。"""
    from environments.simulation.efe.robot_connection_and_control.robot_command_client import EfeEnvClient

    trial_timeout_s = args.efe_trial_timeout_s
    deadline = time.monotonic() + trial_timeout_s if trial_timeout_s is not None else None
    client = EfeEnvClient(base_url=args.efe_base_url, connect_timeout_s=args.efe_connect_timeout_s, deadline=deadline)
    return [], {"client": client}
