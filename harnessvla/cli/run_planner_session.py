# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""harnessvla 命令的入口，解析参数、选择机器人和规划器、准备服务与工具、执行任务、保存结果。"""

# 命令行层负责组织运行；其他模块通过 RobotSpec 和 Planner 接口协作。
from __future__ import annotations
import argparse
import json
import queue
import shlex
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from harnessvla.cli.interactive_terminal import start_first_prompt_resolver, start_interactive_reader
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink, RunStartedEvent
from harnessvla.environment_runtime import RobotSpec, RunConfig, enumerate_robots, get_robot_spec, get_toolkit
from harnessvla.evaluation import RunFinalizationContext
from harnessvla.memory import MemoryManager
from harnessvla.memory import prepare_run_memory as memory_loading
from harnessvla.planner.check_model_connection import CHECK_PLANNERS, EXTERNALLY_CONFIGURED_PLANNERS
from harnessvla.planner.planner_interface import build_planner, codex_sandbox_choices, is_recoverable_agent_error, reasoning_efforts
from harnessvla.session.planner_capture import end_planner_task, start_planner_task, task_config_snapshot
from harnessvla.tools import Toolkit, human_in_the_loop
from harnessvla.utils.mcp_servers import McpServerSpec, load_mcp_config, merge_mcp_servers
from harnessvla.utils.run_logging import get_logger, init_output_dir

logger = get_logger("agent")


# API agent transcript serialization


def strip_images(value):
    """复制数据并移除内联图像，不改动 SDK 对象。"""
    if isinstance(value, list):
        return [strip_images(v) for v in value]
    if isinstance(value, dict):
        if value.get("type") == "image":
            return {"type": "image", "source": {"_omitted_for_transcript": True}}
        if value.get("type") == "image_url":
            return {"type": "image_url", "image_url": {"_omitted_for_transcript": True}}
        return {k: strip_images(v) for k, v in value.items()}
    return value


def serialize_messages(messages: list[dict]) -> list[dict]:
    """写入对话记录前删除消息中的内联图像。"""
    return [{**{k: v for k, v in message.items() if k != "content"}, "content": strip_images(message.get("content"))} for message in messages]


# CLI


def build_argument_parser() -> argparse.ArgumentParser:
    known_robots = enumerate_robots()
    known_robots_text = ", ".join(known_robots) if known_robots else "none"
    argument_parser = argparse.ArgumentParser(
        description="HarnessVLA: Agentic Infrastructure for the Physical World",
        epilog="To verify the LLM backend before starting a run, use harnessvla-check-llm (e.g. harnessvla-check-llm --planner api --model anthropic:claude-opus-4-8).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )

    environment = argument_parser.add_argument_group("Environment")
    environment.add_argument("--robot", dest="robot_name", required=False, choices=known_robots, help="Alias for --env.")
    environment.add_argument("--env", dest="env_name", required=False, choices=known_robots, help=f"Execution environment. Available: {known_robots_text}.")

    planner = argument_parser.add_argument_group("Planner and reasoning")
    planner.add_argument(
        "--planner",
        default="api",
        choices=[*CHECK_PLANNERS, "flash"],
        help="Planner backend. Online planners use an LLM in the loop; "
        "flash is evaluation-only and replays a plan from memory, re-localizing "
        "each waypoint's anchor.",
    )
    planner.add_argument(
        "--model",
        default=None,
        help="Model id. For the 'api' planner, prefix the provider "
        "(e.g. anthropic:claude-opus-4-8, google:Argon, "
        "openai:gpt-5.5, openai-chat:glm-5.2). For CLI/SDK planners this "
        "overrides their default model.",
    )
    planner.add_argument(
        "--base-url",
        default=None,
        help=(
            "API base URL, for the 'api' planner only. Overrides "
            "ANTHROPIC_BASE_URL / GEMINI_BASE_URL / OPENAI_BASE_URL. Other planners use "
            "their existing backend configuration; passing this flag with "
            "one of them is an error rather than a silent no-op."
        ),
    )
    planner.add_argument("--max-turns", type=int, default=100, help="HarnessVLA tool-call budget for the whole task; follow-up input does not reset it.")
    planner.add_argument("--max-tokens", type=int, default=8192)
    planner.add_argument(
        "--reasoning-effort",
        choices=reasoning_efforts,
        default="none",
        help="Planner reasoning effort; supported levels depend on the backend and model. "
        "Gemini CLI supports up to high. For Gemini CLI and OpenCode, none keeps the CLI configuration. Higher effort may improve "
        "task success rate but increases runtime. Defaults to high for api "
        "and none for CLI/SDK planners.",
    )
    planner.add_argument(
        "--no-images",
        action="store_true",
        help="Never send image bytes to the model (api planner only). "
        "Use for text-only models that reject image input "
        "(e.g. 400 \"message type 'image_url' is not supported\"); "
        "read_image then returns the image name instead, with a notice.",
    )
    planner.add_argument(
        "--planner-timeout-s",
        type=int,
        default=None,
        help="Wall-clock cap for online planner runs. "
        "Terminal interactive API/Claude sessions are exempt. "
        "Defaults to CODEX_TIMEOUT_S (codex only), GEMINI_CLI_TIMEOUT_S "
        "(gemini_cli only), CELL_TIMEOUT_S, or 1200.",
    )
    planner.add_argument(
        "--codex-sandbox", choices=codex_sandbox_choices, default="full-access", help="Shell sandbox for the Codex planner. Ignored by other planners."
    )
    planner.add_argument(
        "--claude-code-max-budget-usd",
        type=float,
        default=None,
        help="Spending limit in USD for the claude_code planner. Defaults to MAX_BUDGET_USD env or 10.",
    )

    tools = argument_parser.add_argument_group("External tools")
    tools.add_argument(
        "--mcp-config", default=None, help="Path to an MCP config YAML file. Its mcp_servers section is registered on the robot's toolkit for every run."
    )

    memory = argument_parser.add_argument_group("Memory and exploration")
    memory.add_argument("--memory-profile", choices=["hf", "local"], default=None, help="Memory profile (default: hf for evaluation, local for exploration).")
    memory.add_argument("--memory-dir", default=None, help="Local memory root (environment default when omitted).")
    memory.add_argument("--memory-repo", default=None, help="HF dataset owner/repo or https://huggingface.co/datasets/owner/repo@revision.")
    memory.add_argument("--explore", action="store_true", help="Enable exploration and memory distillation.")

    output = argument_parser.add_argument_group("Run output")
    output.add_argument("--output-dir", default=None)
    output.add_argument(
        "--record-trajectory",
        action="store_true",
        help="Record task, planner, and tool trajectories with api, claude_code, or codex. "
        "Supported environments also record executed actions and VLA predictions. "
        "Action recording is unavailable with --explore.",
    )
    output.add_argument("--verbose", action="store_true", help="Enable DEBUG-level logging for stdout and the run.log file. Defaults to INFO when not set.")

    interface = argument_parser.add_argument_group("User interface")
    interface.add_argument("--dashboard", action="store_true", help="Start a long-lived local Dashboard Session. Session settings are read from the CLI.")
    interface.add_argument("--dashboard-host", default="127.0.0.1", help="Dashboard bind host. Defaults to 127.0.0.1.")
    interface.add_argument("--dashboard-port", type=int, default=0, help="Dashboard port. 0 asks the OS for a free port.")
    interface.add_argument(
        "--dashboard-language",
        choices=["en", "zh-cn"],
        default="en",
        help="Dashboard UI language. 'zh-cn' serves the Chinese translation; defaults to English.",
    )
    interface.add_argument("--tui", "-t", action="store_true", help="TUI mode: opens an interactive cli session.")
    interface.add_argument("--interactive", "-i", dest="tui", action="store_true", help=argparse.SUPPRESS)

    return argument_parser


def _handoff_message(output_dir, session_number: int, session_max: int, *, robot_name: str) -> str:
    """生成探索交接会话的首条消息。"""
    attempts_dir = Path(output_dir) / "attempts"
    prior = sorted(p.name for p in attempts_dir.glob("attempt_*_failed.json")) if attempts_dir.is_dir() else []
    robot_spec = get_robot_spec(robot_name)
    if robot_spec.is_real_robot:
        reset_note = (
            "This is a real-robot continuation: the physical scene is not "
            "automatically reset by toolkit construction. If a restored scene "
            "is required, request operator-mediated scene restoration through "
            "the exposed tools. Wait for the operator to secure held objects "
            "and confirm the scene is safe before the robot resets its posture. "
            "If no such tool is available, stop and ask the operator; do not "
            "substitute a robot-only reset for scene restoration."
        )
    else:
        reset_note = "A fresh toolkit has already restored a clean scene; inspect it before acting."
    return (
        f"You are agent {session_number} of up to {session_max} on this cell. "
        f"{len(prior)} attempt(s) by earlier agents are archived in "
        f"{attempts_dir}/ ({', '.join(prior) if prior else 'none yet'}), and their "
        "working notes are in the memory inbox under wip/.\n\n"
        "Read every archive and the working notes before acting. Do not repeat "
        f"failed approaches. {reset_note}"
    )


def _with_shared_mcp_servers(run_config: RunConfig, shared_servers: tuple[McpServerSpec, ...]) -> RunConfig:
    """合并机器人和公共 MCP 配置，拒绝重复服务名。"""
    if not shared_servers:
        return run_config
    return replace(run_config, mcp_servers=merge_mcp_servers(run_config.mcp_servers, shared_servers))


def start_continuation_session(args, *, output_dir, recipe_tag, dashboard_events, prompt_bundle, prompt_vars, session_number: int, session_max: int):
    """为探索交接创建新的规划器和提示词。"""
    logger.info("=== handing off to agent %d/%d ===", session_number, session_max)
    planner = build_planner(
        args.planner,
        output_dir=output_dir,
        recipe_tag=recipe_tag,
        robot_name=args.robot_name,
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        planner_timeout_s=args.planner_timeout_s,
        reasoning_effort=args.reasoning_effort,
        codex_sandbox=args.codex_sandbox,
        claude_code_max_budget_usd=args.claude_code_max_budget_usd,
        dashboard_events=dashboard_events,
        no_images=args.no_images,
        interactive=args.tui,
    )
    system_prompt = prompt_bundle.render("system", variables={**prompt_vars, "session_number": session_number, "session_max": session_max})
    session_message = _handoff_message(output_dir, session_number, session_max, robot_name=args.robot_name)
    if prompt_vars.get("initial_user_message"):
        session_message += "\n\nOriginal operator task instruction:\n" + str(prompt_vars["initial_user_message"])
    return planner, system_prompt, session_message


def parse_command_line() -> tuple[argparse.ArgumentParser, argparse.Namespace, RobotSpec]:
    """先识别机器人，再补充该机器人的参数并解析完整命令。"""
    argument_parser = build_argument_parser()
    # 不同机器人有不同的必填参数；网页模式允许稍后从界面提交任务。
    early, _ = argument_parser.parse_known_args()
    argument_parser.set_defaults(reasoning_effort="high" if early.planner == "api" else "none")

    # 先处理旧参数别名，保证只加载一次机器人配置。
    if early.env_name is not None:
        if early.robot_name is not None:
            argument_parser.error("--robot and --env are aliases; provide only one of them")
        early.robot_name = early.env_name
    if early.robot_name is None:
        if "-h" not in sys.argv and "--help" not in sys.argv:
            argument_parser.error("--robot is required")
    else:
        robot_spec = get_robot_spec(early.robot_name)
        robot_spec.add_cli_args(argument_parser, use_dashboard=early.dashboard)
    argument_parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS, help="show this help message and exit")
    command_line_options = argument_parser.parse_args()
    command_line_options.robot_name = early.robot_name
    if "--interactive" in sys.argv or "-i" in sys.argv:
        logger.warning("--interactive is deprecated; use --tui instead")
    return argument_parser, command_line_options, robot_spec


def validate_interactive_options(parser: argparse.ArgumentParser, args: argparse.Namespace, robot_spec: RobotSpec) -> None:
    """确认网页、终端与真实机器人的人工交互条件。"""
    if args.dashboard and args.tui:
        parser.error("--dashboard and --tui cannot be used together")
    try:
        external_env_dashboard = (
            robot_spec.is_real_robot and robot_spec.resolve_dashboard is not None and robot_spec.resolve_dashboard(args).get("external_env", False)
        )
    except ValueError as exception:
        parser.error(str(exception))
    if robot_spec.is_real_robot and not (
        (args.explore and robot_spec.supports_human_interactive_exploration)
        or external_env_dashboard
        or (args.dashboard and robot_spec.supports_human_interactive_exploration)
    ):
        if args.dashboard or args.tui:
            option = "--dashboard" if args.dashboard else "--tui"
            guidance = "Run in a plain terminal for operator confirmation."
            if robot_spec.supports_human_interactive_exploration:
                guidance += " Alternatively, use --dashboard."
            parser.error(f"{option} is not supported for this robot in the current mode. " + guidance)
        if sys.stdin is None or not sys.stdin.isatty():
            parser.error("This robot requires a TTY for operator confirmation.")


def validate_planner_options(parser: argparse.ArgumentParser, args: argparse.Namespace, robot_spec: RobotSpec) -> None:
    """确认规划器支持请求的运行模式和连接配置。"""
    if args.base_url and args.planner in EXTERNALLY_CONFIGURED_PLANNERS:
        parser.error(f"--base-url applies to the 'api' planner only; {args.planner} uses its existing backend configuration instead")
    if args.planner == "flash":
        if args.explore:
            parser.error("Flash Mode is evaluation-only; remove --explore")
        if args.mcp_config is not None:
            parser.error("--mcp-config is not supported with --planner flash; Flash Mode replays recorded plans without an LLM planner")
        if robot_spec.run_flash is None:
            parser.error(f"Flash Mode is not supported for robot {args.robot_name!r}")


def validate_exploration_options(parser: argparse.ArgumentParser, args: argparse.Namespace, robot_spec: RobotSpec) -> None:
    """确认探索能力、尝试次数与人工恢复条件。"""
    if args.explore and not robot_spec.supports_exploration:
        detail = " Real-robot exploration requires operator-mediated scene restoration and feedback support." if robot_spec.is_real_robot else ""
        parser.error(f"--explore is not supported for robot {args.robot_name!r}.{detail}")
    if args.explore and getattr(args, "explore_attempts_per_session", 0) < 0:
        parser.error("--explore-attempts-per-session must be nonnegative")
    if args.explore and robot_spec.supports_human_interactive_exploration and not args.dashboard:
        if sys.stdin is None or not sys.stdin.isatty():
            parser.error("Human-interactive exploration requires a TTY for operator reset/verdict feedback")
    if args.explore and args.memory_profile == "hf":
        parser.error("--explore cannot be used with --memory-profile hf")
    if args.explore and getattr(args, "explore_sessions", 1) <= 0:
        parser.error("--explore-sessions must be greater than 0")


def validate_memory_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """确定经验库来源，避免本地目录与远端来源互相覆盖。"""
    args.memory_profile = args.memory_profile or ("local" if args.explore else "hf")
    if args.memory_profile == "hf" and args.memory_dir is not None:
        parser.error("--memory-dir requires --memory-profile local or --explore")
    if args.memory_repo is not None and args.memory_profile == "local":
        parser.error("--memory-repo requires HF evaluation")


class CommandRun:
    """管理单次终端任务的服务、交互和执行结果。"""

    def __init__(self, options: argparse.Namespace, robot_spec: RobotSpec, run_config: RunConfig) -> None:
        self.options = options
        self.robot_spec = robot_spec
        self.run_config = run_config
        self.recipe_tag = run_config.recipe_tag
        self.output_dir = run_config.output_dir
        self.prompt_vars = run_config.prompt_vars
        self.task_desc = run_config.task_desc
        self.robot_name = options.robot_name
        self.human_interactive_exploration = options.explore and robot_spec.supports_human_interactive_exploration
        self.native_cli = options.tui and options.planner == "api"

    def run(self) -> int:
        """依次准备规划、交互与服务，执行任务并保存结果。"""
        self.prepare_planner()
        self.prepare_interaction()
        self.start_runtime()
        self.run_sessions()
        return self.finish_run()

    def prepare_planner(self) -> None:
        """准备日志、记忆、规划器和初始提示词。"""
        self.output_dir = init_output_dir(self.output_dir, verbose=self.options.verbose)
        logger.info("physical agent cmd: %s", shlex.join([sys.executable, *sys.argv]))

        memory_loading.prepare_run_memory(self.options, self.robot_spec, self.run_config)

        self.dashboard_events = NullDashboardEventSink()

        self.planner = build_planner(
            self.options.planner,
            output_dir=self.output_dir,
            recipe_tag=self.recipe_tag,
            robot_name=self.robot_name,
            memory_dir=self.prompt_vars.get("memory_dir"),
            base_url=self.options.base_url,
            model=self.options.model,
            max_tokens=self.options.max_tokens,
            planner_timeout_s=self.options.planner_timeout_s,
            reasoning_effort=self.options.reasoning_effort,
            codex_sandbox=self.options.codex_sandbox,
            claude_code_max_budget_usd=self.options.claude_code_max_budget_usd,
            dashboard_events=self.dashboard_events,
            no_images=self.options.no_images,
            interactive=self.options.tui,
        )
        self.prompt_bundle = self.robot_spec.prompts
        self.prompt_vars = {**self.prompt_vars, "output_dir": self.output_dir}
        self.user_message = self.prompt_bundle.render("user", variables=self.prompt_vars)

    def prepare_interaction(self) -> None:
        """绑定操作员反馈并启动终端输入。"""
        self.operator_input = None
        if self.human_interactive_exploration:
            # 原生 CLI 在运行之间读取输入，终端可供工具交互。
            self.operator_input = human_in_the_loop.HumanInTheLoopInput(interactive=self.options.tui and not self.native_cli)
        self.input_queue: "queue.Queue[str | None] | None" = None
        self.await_first_prompt: "Callable[[], str | None] | None" = None
        if self.options.tui and not self.native_cli:
            self.input_queue = queue.Queue()
            queued_help = (
                "Messages queue until the current turn completes.\n"
                "/interrupt [message] stops the current turn, then sends queued input "
                "(or the supplied message first).\n"
                if self.options.planner in EXTERNALLY_CONFIGURED_PLANNERS
                else ""
            )
            start_interactive_reader(
                self.input_queue,
                first_prompt_default=self.user_message,
                extra_help=queued_help + (self.operator_input.help_text if self.operator_input else ""),
                **({"line_handler": self.operator_input.route_line, "on_close": self.operator_input.close} if self.operator_input is not None else {}),
            )
            logger.info(
                "interactive mode on: the built-in task is pre-filled — "
                "edit it and press Enter, submit it as-is, or clear it to "
                "type your own. Follow-up messages queue until the turn completes; "
                "use /interrupt [message] to interrupt and send ahead of the queue. "
                "/help for commands."
            )
            # 服务启动期间允许用户编辑首条输入。
            self.await_first_prompt = start_first_prompt_resolver(self.input_queue)

    def start_runtime(self) -> None:
        """启动机器人服务并按实际能力渲染提示词。"""
        self.daemons, self.runtime_kwargs = self.robot_spec.init_runtime(self.options, self.output_dir, self.dashboard_events, None)
        try:
            # 服务就绪后按实际能力渲染提示词。
            if self.robot_spec.prepare_prompt_vars is not None:
                self.prompt_vars = {**self.prompt_vars, **self.robot_spec.prepare_prompt_vars(self.options, self.run_config, self.runtime_kwargs)}
                # 运行时能力就绪后重新渲染提示词；终端中的初始文本仅作编辑默认值。
                self.user_message = self.prompt_bundle.render("user", variables=self.prompt_vars)
            self.system_prompt = self.prompt_bundle.render("system", variables=self.prompt_vars)
        except BaseException:
            # 提示词准备失败时仍须清理已启动服务。
            for daemon in self.daemons:
                daemon.stop()
            raise

    def prepare_sessions(self) -> None:
        """读取首条输入并初始化探索会话状态。"""
        self.started_at = time.time()
        self.finish_result, self.messages, self.agent_error = None, [], None
        self.stats: dict = {}
        self.first_user_msg: str | None = self.user_message
        if self.await_first_prompt is not None:
            self.first_user_msg = self.await_first_prompt()
            if self.first_user_msg is None:
                logger.info("no task entered; ending session before start.")
        if self.human_interactive_exploration:
            self.prompt_vars = {**self.prompt_vars, "initial_user_message": self.first_user_msg}
        self.sessions = max(1, int(getattr(self.options, "explore_sessions", 1) or 1))
        if not getattr(self.options, "explore", False):
            self.sessions = 1
        self.recipe_path = ""
        self.solved = False
        self.environment_success: bool | None = None
        self.environment_metrics: dict = {}
        self.memory_manager: MemoryManager | None = None

    def run_sessions(self) -> None:
        """逐个执行会话，发生错误或结束时清理运行资源。"""
        self.prepare_sessions()
        try:
            if self.first_user_msg is not None:
                self.dashboard_events.emit(RunStartedEvent())
            self.session_message = self.first_user_msg
            for self.session_number in range(1, self.sessions + 1):
                if self.session_message is None:
                    break
                self.environment_success, self.environment_metrics = None, {}
                if self.session_number > 1:
                    self.planner, self.system_prompt, self.session_message = start_continuation_session(
                        self.options,
                        output_dir=self.output_dir,
                        recipe_tag=self.recipe_tag,
                        dashboard_events=self.dashboard_events,
                        prompt_bundle=self.prompt_bundle,
                        prompt_vars=self.prompt_vars,
                        session_number=self.session_number,
                        session_max=self.sessions,
                    )
                self.run_one_session()
                if not self.can_continue_sessions():
                    break
        except Exception as exc:
            self.agent_error = f"{type(exc).__name__}: {exc}"
            logger.error("EXCEPTION in agent loop: %s", self.agent_error)
        finally:
            self.close_runtime()

    def can_continue_sessions(self) -> bool:
        """按任务结论、剩余会话和错误类型决定是否继续探索。"""
        verdict = self.finish_result or {}
        if self.solved or verdict.get("operator_aborted") or verdict.get("operator_finished"):
            return False
        if not self.agent_error:
            return True
        recoverable = getattr(self.options, "explore", False) and self.session_number < self.sessions and is_recoverable_agent_error(self.agent_error)
        if recoverable:
            logger.warning("session %d/%d ended with %s; continuing with a fresh handoff", self.session_number, self.sessions, self.agent_error)
        return recoverable

    def close_runtime(self) -> None:
        """关闭操作员输入和本次拥有的服务。"""
        if self.operator_input is not None:
            self.operator_input.close()
        if self.recipe_path:
            logger.info("recipe: %s", self.recipe_path)
        else:
            logger.info("recipe: not written (cell unsolved)")
        for daemon in self.daemons:
            daemon.stop()

    def create_session_toolkit(self) -> Toolkit:
        """按当前模式和会话目录创建工具集。"""
        exploration_options = {}
        if getattr(self.robot_spec, "supports_exploration", False):
            session_dir = self.output_dir / "sessions" / f"session_{self.session_number:03d}"
            exploration_options.update(
                mode="exploration" if self.options.explore else "evaluation",
                attempts_per_session=getattr(self.options, "explore_attempts_per_session", 0),
                state_output_dir=session_dir if self.options.explore else self.output_dir,
            )
            if self.operator_input is not None:
                exploration_options["operator_input"] = self.operator_input
        toolkit = get_toolkit(
            self.robot_name, runtime_kwargs=self.runtime_kwargs, dashboard_events=self.dashboard_events, config=self.run_config, **exploration_options
        )
        return toolkit

    def bind_operator_verdict(self, toolkit: Toolkit) -> None:
        """将操作员结论绑定到当前工具集和输入队列。"""
        if self.operator_input is not None and self.input_queue is not None:

            def accept_verdict(verdict: str, active_toolkit=toolkit) -> bool:
                if not active_toolkit.request_direct_verdict(verdict):
                    return False
                logger.info("/%s accepted: stopping actions, then recording the result and exiting.", verdict)
                # 输入结束用于停止规划，不发送给模型。
                self.input_queue.put(None)
                return True

            self.operator_input.bind_verdict(accept_verdict)

    def run_one_session(self) -> None:
        """创建工具集，执行当前会话并完整清理记录与资源。"""
        toolkit = self.create_session_toolkit()
        self.memory_manager = toolkit.memory
        self.bind_operator_verdict(toolkit)
        task_state = None
        result = None
        self.finish_result = None
        self.environment_success = None
        try:
            if self.options.record_trajectory and self.options.planner != "flash":
                task_state = start_planner_task(
                    toolkit.state, instruction=self.session_message, config=task_config_snapshot(vars(self.options), self.run_config)
                )
            result = self.planner.solve(
                system_prompt=self.system_prompt,
                user_message=self.session_message,
                toolkit=toolkit,
                max_turns=self.options.max_turns,
                input_queue=self.input_queue,
            )
            self.finish_result = result.finish_result
            self.messages += result.messages
            self.stats = result.stats
            self.agent_error = result.error
            if getattr(toolkit, "direct_verdict_requested", False):
                self.finish_result = toolkit.finalize_direct_verdict()
                if self.agent_error:
                    logger.info("Planner stopped after operator verdict: %s", self.agent_error)
                    self.stats["planner_error_at_operator_verdict"] = self.agent_error
            solved_fn = getattr(toolkit, "solved", None)
            if getattr(self.robot_spec, "supports_exploration", False) and callable(solved_fn):
                self.solved = bool(solved_fn())
                self.environment_success = self.solved
                write_recipe = getattr(toolkit, "write_recipe", None)
                if self.solved and callable(write_recipe):
                    self.recipe_path = write_recipe(self.recipe_tag) or self.recipe_path
        finally:
            if self.operator_input is not None and self.input_queue is not None:
                self.operator_input.bind_verdict(None)
            try:
                if self.robot_spec.finalize_run is not None:
                    toolkit.cancel_active_and_wait()
                    solved_fn = getattr(toolkit, "solved", None)
                    self.environment_success = bool(solved_fn()) if callable(solved_fn) else None
                    self.solved = bool(self.environment_success)
                    self.environment_metrics = toolkit.evaluation_metrics(success=self.environment_success)
            finally:
                try:
                    toolkit.close()
                finally:
                    end_planner_task(
                        task_state, result, finish_result=self.finish_result, environment_success=self.environment_success, exception=sys.exc_info()[1]
                    )

    def finish_run(self) -> int:
        """依次保存对话、评测结果和探索记忆。"""
        elapsed = time.time() - self.started_at
        self.save_transcript(elapsed)
        self.finalize_evaluation(elapsed)
        self.publish_exploration_memory()
        return 1 if self.agent_error else 0

    def save_transcript(self, elapsed: float) -> None:
        """保存对话记录并输出用量统计。"""
        transcript_path = Path(self.output_dir) / f"transcript_{self.recipe_tag}.json"
        record = {
            **self.task_desc,
            "model": self.options.model,
            "elapsed_s": round(elapsed, 1),
            "finish": self.finish_result,
            "error": self.agent_error,
            "environment_success": self.environment_success,
            "stats": self.stats,
            "messages": serialize_messages(self.messages),
        }
        with open(transcript_path, "a") as transcript_file:
            json.dump(record, transcript_file, indent=2, default=str)

        logger.info("elapsed: %.1fs", elapsed)
        logger.info(
            "usage: in=%s out=%s tool_calls=%s",
            self.stats.get("total_input_tokens", "?"),
            self.stats.get("total_output_tokens", "?"),
            self.stats.get("tool_calls", "?"),
        )
        logger.info("transcript: %s", transcript_path)

    def finalize_evaluation(self, elapsed: float) -> None:
        """调用机器人评测收尾钩子并记录失败原因。"""
        if self.robot_spec.finalize_run is not None:
            try:
                result_path = self.robot_spec.finalize_run(
                    RunFinalizationContext(
                        output_dir=Path(self.output_dir),
                        robot_name=self.robot_name,
                        task_desc=dict(self.task_desc),
                        environment_success=self.environment_success,
                        environment_metrics=self.environment_metrics,
                        agent_error=self.agent_error,
                        elapsed_s=elapsed,
                        planner=self.options.planner,
                        model=self.options.model,
                        reasoning_effort=self.options.reasoning_effort,
                        max_turns=self.options.max_turns,
                        planner_timeout_s=self.options.planner_timeout_s,
                        finish_result=(dict(self.finish_result) if self.finish_result is not None else None),
                        stats=dict(self.stats),
                    )
                )
                if result_path:
                    logger.info("run result: %s", result_path)
            except Exception as exc:
                self.agent_error = f"result finalization failed: {type(exc).__name__}: {exc}"
                logger.error("%s", self.agent_error)

    def publish_exploration_memory(self) -> None:
        """探索正常结束后按配置发布记忆。"""
        if (
            getattr(self.options, "explore", False)
            and getattr(self.options, "auto_merge_memory", False)
            and not self.agent_error
            and not (self.finish_result or {}).get("operator_aborted")
            and self.memory_manager is not None
        ):
            try:
                merge_result = self.memory_manager.merge_memory(
                    cell_tag=self.run_config.recipe_tag, run_state_dir=self.run_config.output_dir, solved=self.solved
                )
                if merge_result:
                    logger.info("memory merged: %s", merge_result)
            except Exception as exc:
                self.agent_error = f"memory finalization failed: {type(exc).__name__}: {exc}"
                logger.error("%s", self.agent_error)


def main() -> int:
    """准备任务，运行规划与工具循环，最后保存结果并释放本次启动的服务。"""
    parser, args, robot_spec = parse_command_line()
    validate_interactive_options(parser, args, robot_spec)
    validate_planner_options(parser, args, robot_spec)
    validate_exploration_options(parser, args, robot_spec)
    validate_memory_options(parser, args)

    try:
        if args.memory_repo is not None:
            from harnessvla.memory.download_robot_memory import parse_dataset_reference

            parse_dataset_reference(args.memory_repo)
        if robot_spec.validate_args is not None:
            robot_spec.validate_args(args)
        args.shared_mcp_servers = load_mcp_config(args.mcp_config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.dashboard:
        from harnessvla.cli.run_dashboard_session import run_dashboard_session

        return run_dashboard_session(args, robot_spec, parser=parser)

    try:
        run_config = _with_shared_mcp_servers(robot_spec.parse_config(args), args.shared_mcp_servers)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return CommandRun(args, robot_spec, run_config).run()


if __name__ == "__main__":
    sys.exit(main())
