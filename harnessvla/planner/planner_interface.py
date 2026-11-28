# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义所有规划器共享的抽象接口、结果、工具执行和取消约定。"""

from __future__ import annotations
import asyncio
import inspect
import os
import queue
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit, urlunsplit
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.dashboard.planner_interaction import DashboardInteractionPort
from harnessvla.tools.declare_planner_tools import ToolResult
from harnessvla.tools.schedule_planner_tools import Toolkit
from harnessvla.utils.project_paths_and_devices import get_memory_dir, get_repo_root

if TYPE_CHECKING:
    from pydantic_ai.models import Model

#: MCP namespace prefix for HarnessVLA tools (``mcp__<server>__<tool>``).
#: Toolkits expose plain tool names; planners add/strip this prefix.
mcp_tool_prefix = "mcp__harnessvla__"
reasoning_efforts = ("none", "low", "medium", "high", "xhigh")
codex_sandbox_choices = ("read-only", "workspace-write", "full-access")


def resolve_model(planner: str, model: str | None) -> str | None:
    """按显式参数和环境变量优先级选择模型。"""
    return model or (os.environ.get("CODEX_MODEL") if planner == "codex" else None)


def add_mcp_prefix(name: str) -> str:
    """为工具名添加 MCP 命名空间。"""
    if name.startswith(mcp_tool_prefix):
        return name
    return f"{mcp_tool_prefix}{name}"


def strip_mcp_prefix(name: str) -> str:
    """去掉工具名中的 MCP 命名空间。"""
    return name.removeprefix(mcp_tool_prefix)


def normalize_google_endpoint(model: str, base_url: str | None) -> tuple[str, str | None]:
    """拆分完整 Gemini 请求地址，供 Google SDK 使用。"""
    if not base_url or not model.startswith("google:"):
        return model, base_url

    parsed = urlsplit(base_url)
    root_path, marker, endpoint = parsed.path.rpartition("/models/")
    if not marker or not root_path.endswith("/v1beta") or not endpoint.endswith(":generateContent"):
        return model, base_url

    endpoint_model = endpoint.removesuffix(":generateContent")
    if not endpoint_model or "/" in endpoint_model:
        return model, base_url

    if model.removeprefix("google:") != unquote(endpoint_model):
        raise ValueError("--model does not match the model in the Gemini endpoint URL")

    provider_path = root_path.removesuffix("/v1beta")
    provider_base_url = urlunsplit(parsed._replace(path=provider_path))
    return model, provider_base_url


async def wait_for_cleanup(worker: asyncio.Future) -> None:
    """异步完成清理，即使调用方再次收到取消请求。"""
    cancelled = False
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled = True
    worker.result()
    if cancelled:
        raise asyncio.CancelledError


async def cancel_and_wait(cancel: Callable[[], None]) -> None:
    """等待工具结束，不占用可能已满的工具线程池。"""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tool-control") as pool:
        worker = asyncio.get_running_loop().run_in_executor(pool, cancel)
        await wait_for_cleanup(worker)


async def execute_tool(toolkit: Toolkit, name: str, arguments: dict) -> ToolResult:
    """取消期间保留已排队和执行中的工具工作句柄。"""
    worker = asyncio.create_task(asyncio.to_thread(toolkit.execute_tool, name, arguments))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            await cancel_and_wait(toolkit.cancel_active_and_wait)
        finally:
            await wait_for_cleanup(worker)
        raise


class PlannerResult:
    """保存规划结果，结束原因与环境成功状态分开记录。"""

    __slots__ = ("finish_result", "messages", "stats", "error", "stop_reason")

    def __init__(
        self,
        *,
        finish_result: dict | None = None,
        messages: list[dict] | None = None,
        stats: dict | None = None,
        error: str | None = None,
        stop_reason: str | None = None,
    ):
        """初始化可序列化的规划结果。"""
        self.finish_result = finish_result  # {"status": "success"/"failure"/"stuck", "summary": "..."}
        self.messages = messages or []  # serialisable conversation transcript
        self.stats = stats or {}  # {"total_input_tokens", "total_output_tokens", "turns_used", "tool_calls"}
        self.error = error  # str | None  — set when the planner raises
        self.stop_reason = stop_reason


def is_recoverable_agent_error(agent_error: str | None) -> bool:
    """判断错误是否允许开启新的探索会话。"""
    lowered = (agent_error or "").lower()
    return "timed out" in lowered or "planner response truncated" in lowered


def validate_interaction_channels(input_queue: queue.Queue[str | None] | None, dashboard_interaction: DashboardInteractionPort | None) -> None:
    """一个交互会话只消费一个输入源，避免两个读者同时等待。"""
    if input_queue is not None and dashboard_interaction is not None:
        raise ValueError("input_queue and dashboard_interaction cannot be used together")


class Planner(ABC):
    """根据提示词和工具集规划任务并返回执行结果。"""

    @abstractmethod
    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        """运行多轮规划，直到任务结束或预算耗尽。"""
        raise NotImplementedError


# Planner construction


def build_api_model(model: str | None, base_url: str | None = None) -> "Model":
    """解析 API 规划器使用的模型与提供商配置。"""
    if not model:
        raise ValueError(
            "the 'api' planner requires a model id; pass --model with a "
            "provider prefix (e.g. 'anthropic:claude-opus-4-8', "
            "'google:Argon', 'openai:gpt-5.5', "
            "'openai-chat:glm-5.2')."
        )

    if model.startswith("google:"):
        base_url = base_url or os.environ.get("GEMINI_BASE_URL")
    model, base_url = normalize_google_endpoint(model, base_url)

    from pydantic_ai.models import infer_model
    from pydantic_ai.providers import infer_provider, infer_provider_class

    def _provider_factory(provider_name: str):
        """创建指定模型提供商。"""
        if not base_url:
            return infer_provider(provider_name)
        provider_cls = infer_provider_class(provider_name)
        parameters = inspect.signature(provider_cls.__init__).parameters
        kwargs = {}
        if "base_url" in parameters:
            kwargs["base_url"] = base_url
        return provider_cls(**kwargs)

    return infer_model(model, provider_factory=_provider_factory)


def planner_timeout_seconds(explicit: int | None, variable: str = "CELL_TIMEOUT_S") -> int:
    """命令行超时优先，其次读取后端配置，最后使用通用超时。"""
    if explicit is not None:
        return explicit
    return int(os.environ.get(variable, os.environ.get("CELL_TIMEOUT_S", "1200")))


@dataclass(frozen=True)
class PlannerOptions:
    """保存规划器创建参数。"""

    output_dir: str | Path
    recipe_tag: str
    robot_name: str
    base_url: str | None
    model: str | None
    memory_dir: str | Path | None
    max_tokens: int
    planner_timeout_s: int | None
    reasoning_effort: str
    codex_sandbox: str
    claude_code_max_budget_usd: float | None
    dashboard_events: DashboardEventSink
    no_images: bool
    interactive: bool


def create_api_planner(options: PlannerOptions) -> Planner:
    """创建 API 规划器。"""
    from harnessvla.planner.api_loop import ApiAgentLoop

    api_model = build_api_model(options.model, options.base_url)
    return ApiAgentLoop(
        model=api_model,
        max_tokens=options.max_tokens,
        reasoning_effort=options.reasoning_effort,
        dashboard_events=options.dashboard_events,
        no_images=options.no_images,
        timeout_s=planner_timeout_seconds(options.planner_timeout_s),
        interactive=options.interactive,
    )


def create_claude_code_planner(options: PlannerOptions) -> Planner:
    """创建 Claude SDK 规划器并设置费用预算。"""
    from harnessvla.planner.claude_code import ClaudeCodePlanner

    claude_budget_usd = options.claude_code_max_budget_usd
    if claude_budget_usd is None:
        claude_budget_usd = float(os.environ.get("MAX_BUDGET_USD", "10"))
    return ClaudeCodePlanner(
        output_dir=options.output_dir,
        repo_root=get_repo_root(),
        model=options.model or "sonnet",
        timeout_s=planner_timeout_seconds(options.planner_timeout_s),
        max_budget_usd=claude_budget_usd,
        extra_dirs=[str(options.memory_dir or get_memory_dir(options.robot_name))],
        output_path=Path(options.output_dir) / f"claude_{options.recipe_tag}.txt",
        dashboard_events=options.dashboard_events,
        reasoning_effort=options.reasoning_effort,
    )


def create_codex_planner(options: PlannerOptions) -> Planner:
    """创建 Codex 规划器并配置沙箱。"""
    from harnessvla.planner.codex_planner import CodexPlanner

    return CodexPlanner(
        output_dir=options.output_dir,
        repo_root=get_repo_root(),
        model=options.model,
        timeout_s=planner_timeout_seconds(options.planner_timeout_s, "CODEX_TIMEOUT_S"),
        extra_dirs=[str(options.memory_dir or get_memory_dir(options.robot_name))],
        output_path=Path(options.output_dir) / f"codex_{options.recipe_tag}.txt",
        dashboard_events=options.dashboard_events,
        reasoning_effort=options.reasoning_effort,
        sandbox=options.codex_sandbox,
    )


def create_gemini_cli_planner(options: PlannerOptions) -> Planner:
    """创建 Gemini CLI 规划器。"""
    from harnessvla.planner.gemini_cli import GeminiCliPlanner

    return GeminiCliPlanner(
        output_dir=str(options.output_dir),
        model=options.model,
        timeout_s=planner_timeout_seconds(options.planner_timeout_s, "GEMINI_CLI_TIMEOUT_S"),
        output_path=Path(options.output_dir) / f"gemini_{options.recipe_tag}.txt",
        dashboard_events=options.dashboard_events,
        reasoning_effort=options.reasoning_effort,
    )


def create_opencode_planner(options: PlannerOptions) -> Planner:
    """创建 OpenCode 规划器。"""
    from harnessvla.planner.opencode_planner import OpenCodePlanner

    return OpenCodePlanner(
        output_dir=str(options.output_dir),
        model=options.model,
        timeout_s=planner_timeout_seconds(options.planner_timeout_s, "CELL_TIMEOUT_S"),
        output_path=Path(options.output_dir) / f"opencode_{options.recipe_tag}.txt",
        dashboard_events=options.dashboard_events,
        reasoning_effort=options.reasoning_effort,
    )


def create_flash_planner(options: PlannerOptions) -> Planner:
    """创建记忆计划回放器。"""
    from harnessvla.planner.replay_plan_planner import FlashPlanner

    return FlashPlanner(recipe_tag=options.recipe_tag, robot_name=options.robot_name)


planner_factories: dict[str, Callable[[PlannerOptions], Planner]] = {
    "api": create_api_planner,
    "claude_code": create_claude_code_planner,
    "codex": create_codex_planner,
    "gemini_cli": create_gemini_cli_planner,
    "opencode": create_opencode_planner,
    "flash": create_flash_planner,
}


def build_planner(
    planner_type: str,
    *,
    output_dir: str | Path,
    recipe_tag: str,
    robot_name: str,
    base_url: str | None = None,
    model: str | None = None,
    memory_dir: str | Path | None = None,
    max_tokens: int = 8192,
    planner_timeout_s: int | None = None,
    reasoning_effort: str = "none",
    codex_sandbox: str = "full-access",
    claude_code_max_budget_usd: float | None = None,
    dashboard_events: DashboardEventSink,
    no_images: bool = False,
    interactive: bool = False,
) -> Planner:
    """按后端创建规划器；各后端只处理自己的构造参数。"""
    try:
        create_planner = planner_factories[planner_type]
    except KeyError as exception:
        raise ValueError(f"unknown planner_type: {planner_type}") from exception

    options = PlannerOptions(
        output_dir=output_dir,
        recipe_tag=recipe_tag,
        robot_name=robot_name,
        base_url=base_url,
        model=model,
        memory_dir=memory_dir,
        max_tokens=max_tokens,
        planner_timeout_s=planner_timeout_s,
        reasoning_effort=reasoning_effort,
        codex_sandbox=codex_sandbox,
        claude_code_max_budget_usd=claude_code_max_budget_usd,
        dashboard_events=dashboard_events,
        no_images=no_images,
        interactive=interactive,
    )
    return create_planner(options)
