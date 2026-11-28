# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""从命令行启动 Dashboard 会话，并将网页任务请求交给运行流程。"""

from __future__ import annotations
import argparse
import copy
import json
import shlex
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from harnessvla.cli.run_planner_session import _handoff_message, _with_shared_mcp_servers, serialize_messages
from harnessvla.dashboard.dashboard_events import RunStartedEvent
from harnessvla.environment_runtime import get_toolkit
from harnessvla.evaluation import RunFinalizationContext
from harnessvla.memory import MemoryManager
from harnessvla.planner.planner_interface import build_planner, is_recoverable_agent_error
from harnessvla.session.planner_capture import end_planner_task, start_planner_task, task_config_snapshot
from harnessvla.utils.project_paths_and_devices import get_memory_dir
from harnessvla.utils.run_logging import get_logger, init_output_dir

if TYPE_CHECKING:
    from harnessvla.dashboard.dashboard_runtime_state import ClaimedTask, DashboardState
    from harnessvla.environment_runtime.robot_spec import RobotSpec
    from harnessvla.utils.manage_background_processes import ProcessDaemon

logger = get_logger("agent")


def run_dashboard_session(args: argparse.Namespace, robot_spec: RobotSpec, *, parser: argparse.ArgumentParser) -> int:
    """运行持久 Dashboard 会话，依次创建独立任务。"""
    if robot_spec.resolve_dashboard is None:
        parser.error(f"robot {robot_spec.name!r} does not support Dashboard control")
    try:
        dashboard_spec = robot_spec.resolve_dashboard(args)
    except ValueError as exc:
        parser.error(str(exc))
    if robot_spec.is_real_robot and not dashboard_spec.get("external_env", False) and not robot_spec.supports_human_interactive_exploration:
        parser.error("Physical Dashboard control requires a robot runtime with human confirmation.")
    from harnessvla.dashboard.dashboard_runtime_state import DashboardState
    from harnessvla.dashboard.dashboard_session_controller import DashboardSessionController
    from harnessvla.dashboard.dashboard_web_server import DashboardServer
    from harnessvla.utils.project_paths_and_devices import get_repo_root

    runtime_components = tuple(
        component for component in dashboard_spec["runtime_components"] if not component.get("planners") or args.planner in component["planners"]
    )
    dashboard_spec = {**dashboard_spec, "runtime_components": runtime_components}
    shared_components = {component["name"] for component in runtime_components if component["scope"] == "shared"}
    unique_components = {component["name"] for component in runtime_components if component["scope"] == "unique"}

    if getattr(args, "env_endpoint", None) is not None and not (
        dashboard_spec.get("external_env", False) or (robot_spec.is_real_robot and robot_spec.supports_human_interactive_exploration)
    ):
        parser.error("Dashboard task control cannot use --env-endpoint because each TaskRun requires a fresh owned env_server")
    if dashboard_spec.get("external_env", False) and not getattr(args, "env_endpoint", None):
        parser.error("--env-endpoint is required for this external-environment Dashboard")
    if args.planner == "api" and not args.model:
        parser.error("--model is required when --planner=api")

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        session_root = get_repo_root() / "logs" / f"{timestamp}_dashboard_session"
    else:
        session_root = Path(args.output_dir)
    session_root = init_output_dir(session_root, verbose=args.verbose)
    logger.info("physical agent cmd: %s", shlex.join([sys.executable, *sys.argv]))

    state = DashboardState(output_dir=session_root, dashboard_spec=dashboard_spec)
    dashboard_server = DashboardServer(
        host=args.dashboard_host,
        port=args.dashboard_port,
        language=args.dashboard_language,
        state=state,
        planner=args.planner,
        model=args.model,
        base_url=args.base_url,
    )
    dashboard_url = dashboard_server.start()
    print(f"Dashboard: {dashboard_url}", flush=True)
    logger.info("Dashboard: %s", dashboard_url)

    # Shared robot services may validate memory before a task is claimed.
    # Robots with a preparation hook select memory at each task boundary instead.
    if robot_spec.prepare_memory is None and not getattr(args, "explore", False) and getattr(args, "memory_profile", "hf") == "hf":
        if args.memory_repo is not None:
            from harnessvla.memory.download_robot_memory import cache_robot_memory_dataset

            args.memory_dir = str(cache_robot_memory_dataset(args.memory_repo, robot_spec.name))
        else:
            MemoryManager(get_memory_dir(robot_spec.name)).sync(remote_repo=robot_spec.memory_repo_id)

    controller = DashboardSessionController(
        state=state,
        start_shared=lambda: robot_spec.init_runtime(args, session_root, state, shared_components),
        run_task=lambda claimed, shared: run_dashboard_task(
            args=args,
            robot_spec=robot_spec,
            state=state,
            claimed=claimed,
            shared_runtime_kwargs=shared,
            unique_components=unique_components,
            session_root=session_root,
        ),
    )
    try:
        controller.run()
        if state.session_state == "fatal":
            logger.error("Dashboard Session is fatal. Still serving at %s; press Ctrl+C to stop.", dashboard_url)
            threading.Event().wait()
    except KeyboardInterrupt:
        state.request_shutdown()
    return 0


class DashboardTaskRun:
    """管理独立网页任务，借用会话服务并清理任务自有资源。"""

    def __init__(self, *, args, robot_spec, state, claimed, shared_runtime_kwargs, unique_components, session_root):
        self.options = args
        self.robot = robot_spec
        self.dashboard = state
        self.task_request = claimed
        self.shared_runtime = shared_runtime_kwargs
        self.unique_components = unique_components
        self.session_root = session_root

    def run(self) -> str | None:
        """准备任务，执行会话，并按固定顺序清理和保存结果。"""
        self.prepare_task()
        try:
            self.start_task_runtime()
            if not self.dashboard.task_replacement_requested:
                self.run_planner_sessions()
        except KeyboardInterrupt:
            self.dashboard.request_shutdown()
            self.agent_error = "Dashboard interrupted by operator."
        except Exception as exception:
            logger.error("EXCEPTION in Dashboard TaskRun %04d: %s", self.task_request.number, exception)
            self.agent_error = str(exception)
        finally:
            self.close_task_runtime()
            self.save_transcript()
        self.publish_memory()
        self.finalize_evaluation()
        return self.agent_error

    def can_continue_sessions(self) -> bool:
        """结合任务替换、操作员结论和错误类型判断是否续接。"""
        if self.solved or self.dashboard.task_replacement_requested or (self.finish_result or {}).get("operator_finished"):
            return False
        if not self.agent_error:
            return True
        recoverable = self.session_number < self.session_count and is_recoverable_agent_error(self.agent_error)
        if recoverable:
            logger.warning("session %d/%d ended with %s; continuing with a fresh handoff", self.session_number, self.session_count, self.agent_error)
        return recoverable

    def prepare_task(self) -> None:
        """解析任务参数、绑定记忆并初始化运行结果。"""
        self.human_interactive_run = self.robot.is_real_robot and self.robot.supports_human_interactive_exploration
        self.task_options = copy.copy(self.options)
        for name, value in self.task_request.request.items():
            setattr(self.task_options, name, value)
        if self.task_options.explore and not self.robot.supports_exploration:
            raise ValueError(f"--explore is not supported for robot {self.robot.name!r}")
        self.task_options.output_dir = str(self.task_request.output_dir)
        self.run_config = _with_shared_mcp_servers(self.robot.parse_config(self.task_options), getattr(self.task_options, "shared_mcp_servers", ()))
        from harnessvla.memory.prepare_run_memory import prepare_run_memory

        prepare_run_memory(self.task_options, self.robot, self.run_config)
        self.output_dir = init_output_dir(self.run_config.output_dir, verbose=self.options.verbose)

        self.recipe_tag = self.run_config.recipe_tag
        self.finish_result = None
        self.messages: list[dict] = []
        self.stats: dict = {}
        self.agent_error: str | None = None
        self.task_daemons: list[ProcessDaemon] = []
        self.recipe_path = ""
        self.started_at = time.time()
        self.solved = False
        self.memory_manager = None
        self.environment_success = None
        self.environment_metrics: dict = {}

    def start_task_runtime(self) -> None:
        """启动任务独有服务，共享服务保持会话所有权。"""
        self.task_daemons, self.task_runtime = self.robot.init_runtime(self.task_options, self.output_dir, self.dashboard, self.unique_components)

    def run_planner_sessions(self) -> None:
        """按已连接能力渲染提示词，依次执行规划会话。"""
        self.runtime_clients = {**self.task_runtime, **self.shared_runtime}
        self.prompt_variables = {**self.run_config.prompt_vars, "output_dir": self.output_dir}
        # Refine the prompt with the connected task's own capabilities
        # before any render, so prompt and toolkit describe one tool set.
        if self.robot.prepare_prompt_vars is not None:
            self.prompt_variables = {**self.prompt_variables, **self.robot.prepare_prompt_vars(self.task_options, self.run_config, self.runtime_clients)}
        self.session_message = self.robot.prompts.render("user", variables=self.prompt_variables)
        self.session_count = max(1, int(getattr(self.task_options, "explore_sessions", 1) or 1))
        if not getattr(self.task_options, "explore", False):
            self.session_count = 1
        if not self.dashboard.task_replacement_requested:
            self.dashboard.emit(RunStartedEvent())
        for self.session_number in range(1, self.session_count + 1):
            if self.dashboard.task_replacement_requested or self.dashboard.task_finalization_cancelled:
                break
            self.run_one_session()
            if not self.can_continue_sessions():
                break

    def run_one_session(self) -> None:
        """创建工具和规划器，执行后完整关闭记录和资源。"""
        self.environment_success, self.environment_metrics = None, {}
        if self.session_number > 1:
            logger.info("=== handing off to agent %d/%d ===", self.session_number, self.session_count)
            self.session_message = _handoff_message(self.output_dir, self.session_number, self.session_count, robot_name=self.options.robot_name)
        system_prompt = self.robot.prompts.render(
            "system", variables={**self.prompt_variables, "session_number": self.session_number, "session_max": self.session_count}
        )
        state_output_dir = self.output_dir
        if getattr(self.task_options, "explore", False):
            state_output_dir = self.output_dir / "sessions" / f"session_{self.session_number:03d}"
            self.dashboard.begin_planner_session(video_path=state_output_dir / "episode.mp4")
        if self.robot.supports_exploration:
            operator_kwargs = {}
            if self.human_interactive_run:
                from harnessvla.tools.human_in_the_loop import HumanInTheLoopInput

                self.dashboard.operator_exploration = bool(self.task_options.explore)
                self.dashboard.operator = HumanInTheLoopInput(interactive=True, on_change=self.dashboard.operator_changed)
                operator_kwargs["operator_input"] = self.dashboard.operator
            toolkit = get_toolkit(
                self.options.robot_name,
                runtime_kwargs=self.runtime_clients,
                dashboard_events=self.dashboard,
                config=self.run_config,
                mode="exploration" if self.task_options.explore else "evaluation",
                attempts_per_session=getattr(self.task_options, "explore_attempts_per_session", 0),
                state_output_dir=state_output_dir,
                **operator_kwargs,
            )
        else:
            toolkit = get_toolkit(self.options.robot_name, runtime_kwargs=self.runtime_clients, dashboard_events=self.dashboard, config=self.run_config)
        self.solved = False
        self.dashboard.bind_toolkit(toolkit)
        self.memory_manager = toolkit.memory
        task_state = None
        result = None
        self.finish_result = None
        self.environment_success = None
        try:
            if self.task_options.record_trajectory and self.task_options.planner != "flash":
                task_state = start_planner_task(
                    toolkit.state, instruction=self.session_message, config=task_config_snapshot(vars(self.task_options), self.run_config)
                )
            planner = build_planner(
                self.task_options.planner,
                output_dir=self.output_dir,
                recipe_tag=self.recipe_tag,
                robot_name=self.options.robot_name,
                base_url=self.options.base_url,
                model=self.task_options.model,
                memory_dir=self.run_config.prompt_vars.get("memory_dir"),
                max_tokens=self.options.max_tokens,
                planner_timeout_s=self.options.planner_timeout_s,
                reasoning_effort=self.options.reasoning_effort,
                codex_sandbox=self.options.codex_sandbox,
                claude_code_max_budget_usd=self.options.claude_code_max_budget_usd,
                dashboard_events=self.dashboard,
                no_images=self.options.no_images,
            )
            result = planner.solve(
                system_prompt=system_prompt,
                user_message=self.session_message,
                toolkit=toolkit,
                max_turns=self.options.max_turns,
                dashboard_interaction=self.dashboard,
            )
            self.finish_result = result.finish_result
            self.messages += result.messages
            self.stats = result.stats
            self.agent_error = result.error
            if self.human_interactive_run and toolkit.direct_verdict_requested:
                self.finish_result = toolkit.finalize_direct_verdict()
                if self.agent_error:
                    self.stats["planner_error_at_operator_verdict"] = self.agent_error
            if self.robot.supports_exploration:
                self.solved = bool(toolkit.solved())
                self.environment_success = self.solved
                if self.solved:
                    self.recipe_path = toolkit.write_recipe(self.recipe_tag) or self.recipe_path
        finally:
            try:
                self.dashboard.unbind_toolkit(toolkit)
                if self.robot.finalize_run is not None:
                    toolkit.cancel_active_and_wait()
                    self.environment_success = bool(toolkit.solved())
                    self.solved = self.environment_success
                    self.environment_metrics = toolkit.evaluation_metrics(success=self.environment_success)
            finally:
                try:
                    toolkit.close()
                finally:
                    end_planner_task(
                        task_state,
                        result,
                        finish_result=self.finish_result,
                        environment_success=self.environment_success,
                        exception=sys.exc_info()[1],
                        cancelled_reason=(
                            "task_replaced" if self.dashboard.task_replacement_requested else "operator" if self.dashboard.task_finalization_cancelled else None
                        ),
                    )

    def close_task_runtime(self) -> None:
        """关闭人工输入并逆序释放任务自有服务。"""
        if self.human_interactive_run and self.dashboard.operator is not None:
            self.dashboard.operator.close()
            self.dashboard.operator = None
        cleanup_errors: list[str] = []
        if self.recipe_path:
            logger.info("recipe: %s", self.recipe_path)
        else:
            logger.info("recipe: not written (cell unsolved)")
        for daemon in reversed(self.task_daemons):
            try:
                daemon.stop()
            except Exception as exception:
                cleanup_errors.append(f"robot cleanup failed: {exception}")
        if cleanup_errors:
            cleanup_error = "; ".join(cleanup_errors)
            if self.agent_error is None:
                self.agent_error = cleanup_error
            else:
                logger.warning("%s", cleanup_error)

    def save_transcript(self) -> None:
        """保存任务对话记录，并恢复会话日志目录。"""
        transcript_path = self.output_dir / f"transcript_{self.run_config.recipe_tag}.json"
        record = {
            **self.run_config.task_desc,
            "model": self.task_options.model,
            "elapsed_s": round(time.time() - self.started_at, 1),
            "finish": self.finish_result,
            "environment_success": self.environment_success,
            "stats": self.stats,
            "messages": serialize_messages(self.messages),
        }
        try:
            with open(transcript_path, "a") as transcript_file:
                json.dump(record, transcript_file, indent=2, default=str)
        except Exception as exception:
            logger.warning("failed to write TaskRun transcript %s: %s", transcript_path, exception)
        init_output_dir(self.session_root, verbose=self.options.verbose)

    def publish_memory(self) -> None:
        """未被替换或取消时，按配置发布探索记忆。"""
        if (
            getattr(self.task_options, "explore", False)
            and getattr(self.task_options, "auto_merge_memory", False)
            and not self.agent_error
            and not self.dashboard.task_finalization_cancelled
            and self.memory_manager is not None
        ):
            try:
                merge_result = self.memory_manager.merge_memory(
                    cell_tag=self.run_config.recipe_tag, run_state_dir=self.run_config.output_dir, solved=self.solved
                )
                if merge_result:
                    logger.info("run finalized: %s", merge_result)
            except Exception as exception:
                warning = f"memory finalization failed: {type(exception).__name__}: {exception}"
                logger.warning("%s", warning)
                self.dashboard.report_task_warning(warning)

    def finalize_evaluation(self) -> None:
        """调用机器人评测收尾并保留原有错误优先级。"""
        if self.robot.finalize_run is not None:
            try:
                self.robot.finalize_run(
                    RunFinalizationContext(
                        output_dir=Path(self.output_dir),
                        robot_name=self.robot.name,
                        task_desc=dict(self.run_config.task_desc),
                        environment_success=self.environment_success,
                        environment_metrics=self.environment_metrics,
                        agent_error=self.agent_error,
                        elapsed_s=time.time() - self.started_at,
                        planner=self.options.planner,
                        model=self.options.model,
                        reasoning_effort=self.options.reasoning_effort,
                        max_turns=self.options.max_turns,
                        planner_timeout_s=self.options.planner_timeout_s,
                        finish_result=dict(self.finish_result) if self.finish_result is not None else None,
                        stats=dict(self.stats),
                    )
                )
            except Exception as exception:
                finalization_error = f"result finalization failed: {type(exception).__name__}: {exception}"
                if self.agent_error:
                    logger.warning("%s", finalization_error)
                else:
                    self.agent_error = finalization_error


def run_dashboard_task(
    *,
    args: argparse.Namespace,
    robot_spec: RobotSpec,
    state: DashboardState,
    claimed: ClaimedTask,
    shared_runtime_kwargs: dict[str, Any],
    unique_components: set[str],
    session_root: Path,
) -> str | None:
    """使用会话共享服务执行一次独立任务。"""
    return DashboardTaskRun(
        args=args,
        robot_spec=robot_spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs=shared_runtime_kwargs,
        unique_components=unique_components,
        session_root=session_root,
    ).run()
