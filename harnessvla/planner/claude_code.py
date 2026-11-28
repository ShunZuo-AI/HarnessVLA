# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""接入 Claude Agent SDK，把工具与观测交给 Claude 会话。"""

from __future__ import annotations
import asyncio
import contextlib
import dataclasses
import json
import queue
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4
from harnessvla.dashboard.dashboard_events import DashboardEventSink, TranscriptEvent, UsageEvent
from harnessvla.dashboard.planner_control import PlannerInteractionControl
from harnessvla.dashboard.planner_interaction import DashboardInteractionPort, DashboardMessage
from harnessvla.planner.check_model_connection import redact_secrets
from harnessvla.planner.planner_interface import (
    Planner,
    PlannerResult,
    add_mcp_prefix,
    cancel_and_wait,
    execute_tool,
    strip_mcp_prefix,
    validate_interaction_channels,
    wait_for_cleanup,
)
from harnessvla.planner.utils.agent_runtime import AgentArtifacts, short_json, write_jsonl
from harnessvla.planner.utils.agent_session import TerminalInteraction
from harnessvla.planner.utils.http_mcp_server import mcp_result
from harnessvla.planner.utils.read_sdk_fields import get_field, jsonable
from harnessvla.session import MissingInfo, Payload
from harnessvla.session.claude_capture import ClaudeTraceCapture
from harnessvla.session.env_capture import ToolCallCapture
from harnessvla.tools import Toolkit, ToolResult
from harnessvla.utils.project_paths_and_devices import get_repo_root
from harnessvla.utils.run_logging import get_logger, init_output_dir
from harnessvla.utils.substitute_template_variables import substitute

logger = get_logger("claude")

max_stream_buffer_bytes = 8 * 1024 * 1024

# Public backend


class ClaudeCodePlanner(Planner):
    """使用 Claude Agent SDK 的规划器。"""

    def __init__(
        self,
        *,
        output_dir: str,
        dashboard_events: DashboardEventSink,
        repo_root: str | Path | None = None,
        model: str = "sonnet",
        allowed_tools: str = "Bash Read Write Glob Grep",
        timeout_s: int = 600,
        max_budget_usd: float = 10.0,
        extra_dirs: list[str] | None = None,
        output_path: str | Path | None = None,
        reasoning_effort: str = "none",
    ):
        """初始化 Claude Agent SDK 后端。"""
        self._output_dir = str(output_dir)
        self._repo_root = str(repo_root) if repo_root else str(get_repo_root())
        self._model = model
        self._allowed_tools = allowed_tools
        self._timeout_s = timeout_s
        self._max_budget_usd = max_budget_usd
        self._extra_dirs = extra_dirs or []
        self._output_path = Path(output_path) if output_path else None
        self._dashboard_events = dashboard_events
        self._reasoning_effort = reasoning_effort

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
        """根据提示词运行 Claude SDK 会话。"""
        prompt = f"{system_prompt}\n\n{user_message}" if system_prompt else user_message
        validate_interaction_channels(input_queue, dashboard_interaction)
        try:
            return asyncio.run(
                self._solve_async(prompt, toolkit=toolkit, max_turns=max_turns, input_queue=input_queue, dashboard_interaction=dashboard_interaction)
            )
        finally:
            toolkit.set_tool_budget(None)

    async def _solve_async(
        self,
        prompt: str,
        *,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        import claude_agent_sdk

        toolkit.set_tool_budget(max_turns)
        artifacts = AgentArtifacts("claude_agent_sdk", self._output_path)
        recorder = ClaudeEventRecorder(dashboard_events=self._dashboard_events)
        terminal = TerminalInteraction(input_queue) if input_queue is not None else None
        interaction = terminal if terminal is not None else dashboard_interaction
        init_output_dir(self._output_dir)
        try:
            task = toolkit.state.get_task()
        except RuntimeError:
            task = None
        run_id = uuid4().hex if task is not None and task.status == "running" else None
        capture = None
        error = None
        reader = None
        with artifacts.output_path.open("w") as output, artifacts.raw_stream_path.open("w") as raw:

            def emit(message: Any) -> None:
                write_jsonl(raw, message_to_json(message))
                if rendered := recorder.observe(message):
                    output.write(rendered)
                    output.flush()
                    logger.info(rendered.rstrip())

            def emit_user(text: str | None = None) -> None:
                display = "[initial task instructions submitted]" if text is None else text
                output.write(f"\n[user] {display}\n")
                output.flush()
                self._dashboard_events.emit(TranscriptEvent({"type": "initial_prompt"} if text is None else {"type": "user", "text": text}))

            control = (
                PlannerInteractionControl(
                    interaction=interaction,
                    cancel_active_and_wait=toolkit.cancel_active_and_wait,
                    resume_calls=toolkit.resume_calls,
                    emit_user=emit_user,
                    emit_initial_user=emit_user,
                    queue_until_complete=True,
                )
                if interaction is not None
                else None
            )
            try:
                options = self._build_options(
                    claude_agent_sdk, toolkit=toolkit, on_tool_result=lambda name, result: driver.observe_tool_result(name, result), run_id=run_id
                )
                if run_id is not None:
                    capture = ClaudeTraceCapture(toolkit.state, run_id, prompt, options)
                driver = ClaudeSessionDriver(sdk=claude_agent_sdk, options=options, recorder=recorder, emit=emit, toolkit=toolkit, control=control)
                if terminal is not None:
                    reader = asyncio.create_task(terminal.read_input())
                # Human-supervised terminal sessions have no wall-clock cap.
                await asyncio.wait_for(driver.run(prompt), timeout=None if terminal is not None else self._timeout_s)
                error = recorder.error or driver.error
                if error:
                    write_jsonl(raw, {"type": "error", "message": error})
                if toolkit.tool_limit_reached:
                    artifacts.stop_reason = "tool_limit"
            except asyncio.TimeoutError:
                error = f"Claude Agent SDK timed out after {self._timeout_s}s"
                write_jsonl(raw, {"type": "timeout", "message": error})
            except Exception as exc:
                error = redact_secrets(f"{type(exc).__name__}: {exc}")
                write_jsonl(raw, {"type": "error", "message": error})
            finally:
                if control is not None:
                    control.end()
                if reader is not None:
                    await reader
                if capture is not None:
                    await wait_for_cleanup(asyncio.create_task(capture.finish()))
            if error:
                output.write(f"\n[cc-planner] {error}\n")
                logger.info("[cc-planner] %s", error)

        return artifacts.result(
            finish_result=recorder.finish_result,
            final_response=None,
            stats={**recorder.stats(), "turns_used": toolkit.tool_calls_used, **({"claude_trace": capture.stats} if capture else {})},
            error=error or recorder.error,
        )

    def _build_options(self, sdk: Any, *, toolkit: Toolkit, on_tool_result: Callable[[str, ToolResult], None] | None = None, run_id: str | None = None) -> Any:
        allowed = [part for part in self._allowed_tools.replace(",", " ").split() if part]
        builtins = [name for name in allowed if "__" not in name]
        allowed.extend(add_mcp_prefix(declaration.name) for declaration in toolkit.list_tools())

        thinking = {"type": "disabled"} if self._reasoning_effort == "none" else None
        effort = None if self._reasoning_effort == "none" else self._reasoning_effort
        return sdk.ClaudeAgentOptions(
            cwd=self._repo_root,
            model=self._model,
            max_budget_usd=self._max_budget_usd,
            max_buffer_size=max_stream_buffer_bytes,
            tools=builtins or None,
            allowed_tools=list(dict.fromkeys(allowed)),
            mcp_servers={"harnessvla": build_harnessvla_server(sdk, toolkit=toolkit, on_tool_result=on_tool_result, run_id=run_id)},
            add_dirs=[self._output_dir, *self._extra_dirs],
            # Ignore user/project .claude configuration; HarnessVLA owns the loop.
            setting_sources=[],
            thinking=thinking,
            effort=effort,
            stderr=lambda line: logger.debug("[claude-sdk] %s", line.rstrip()),
        )


# SDK session driver


class ClaudeSessionDriver:
    """管理 SDK 客户端、排队轮次和消息读取器。"""

    def __init__(
        self,
        *,
        sdk: Any,
        options: Any,
        recorder: "ClaudeEventRecorder",
        emit: Callable[[Any], None],
        toolkit: Toolkit,
        control: PlannerInteractionControl | None = None,
    ) -> None:
        self._sdk = sdk
        self._options = options
        self._recorder = recorder
        self._emit = emit
        self._toolkit = toolkit
        self._control = control
        self._client: Any | None = None
        self._turn_done = asyncio.Event()
        self._turn_done.set()
        self._interrupting = False
        self._finished = asyncio.Event()
        self.error: str | None = None

    def observe_tool_result(self, name: str, result: ToolResult) -> None:
        """预算耗尽前记录工具给出的最终结论。"""
        self._recorder.observe_tool_result(name, result)
        if self._toolkit.tool_limit_reached:
            self._finished.set()

    async def run(self, prompt: str) -> None:
        """执行单轮请求或复用客户端接收后续轮次。"""
        tasks: list[asyncio.Task[Any]] = []
        # Enter and exit the SDK context in the same task: its transport owns
        # an AnyIO task group. Drain tools before closing that transport.
        async with contextlib.AsyncExitStack() as stack:
            try:
                self._client = await stack.enter_async_context(self._sdk.ClaudeSDKClient(options=self._options))
                await self.query(prompt)
                if self._control is not None:
                    await self._control.start()
                tasks.append(asyncio.create_task(self._consume()))
                tasks.append(asyncio.create_task(self._finished.wait()))
                if self._control is not None:
                    tasks.append(asyncio.create_task(self._control.run(self)))
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    await task
                if self._finished.is_set():
                    await asyncio.to_thread(self._toolkit.wait_for_calls)
            finally:
                if self._control is not None:
                    self._control.end()
                try:
                    await cancel_and_wait(self._toolkit.cancel_active_and_wait)
                except Exception as exception:
                    self.error = redact_secrets(f"Toolkit cleanup failed: {exception}")
                    logger.error("%s", self.error)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    self._client = None

    async def query(self, text: str) -> None:
        """上一轮结束后提交新的用户请求。"""
        if not self._turn_done.is_set():
            raise RuntimeError("Cannot submit while a Claude turn is active")
        self._turn_done.clear()
        try:
            await self._client.query(text)
        except BaseException:
            self._turn_done.set()
            raise

    async def submit(self, message: DashboardMessage) -> int:
        """将队列输入作为新的 Claude 请求提交。"""
        await self.query(message.text)
        return 1

    async def interrupt(self) -> int:
        """等待中断轮次结果后再接收新输入。"""
        if self._turn_done.is_set():
            return 0
        self._interrupting = True
        self._recorder.suppress_next_result_error = True
        try:
            await self._client.interrupt()
            # The SDK acknowledgement can precede old tool request completion.
            await asyncio.wait_for(self._turn_done.wait(), timeout=15)
        except BaseException:
            self._recorder.suppress_next_result_error = False
            raise
        finally:
            self._interrupting = False
        return 1

    async def _consume(self) -> None:
        async for message in self._client.receive_messages():
            self._emit(message)
            completed = _kind(message) == "ResultMessage"
            if completed:
                self._turn_done.set()
            # A confirmed finish ends the task before queued input can flush.
            if self._recorder.finish_result is not None:
                return
            if completed and not self._interrupting:
                if self._control is None:
                    return
                await self._control.complete(self)


# Observation layer


@dataclass
class ClaudeEventRecorder:
    """读取 SDK 消息，输出文本并累计统计。"""

    dashboard_events: DashboardEventSink
    turns: int = 0
    _seen_assistant_ids: set[str] = field(default_factory=set)
    tool_calls: int = 0
    tool_names: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(
        default_factory=lambda: {"total_input_tokens": 0, "total_output_tokens": 0, "total_cache_creation_input_tokens": 0, "total_cache_read_input_tokens": 0}
    )
    total_cost_usd: float | None = None
    finish_result: dict[str, Any] | None = None
    error: str | None = None
    #: 用户中断后的首个结果不计为运行失败，随后清除此标记。
    suppress_next_result_error: bool = False

    def stats(self) -> dict[str, int | float | None]:
        return {"tool_calls": self.tool_calls, "total_cost_usd": self.total_cost_usd, **self.usage}

    def observe_tool_result(self, name: str, result: ToolResult) -> None:
        """只接受工具集确认的最终结束结果。"""
        if name == "finish" and not result.is_error and result.data.get("_finish") is True and self.finish_result is None:
            self.finish_result = dict(result.data)

    def observe(self, message: Any) -> str:
        kind = _kind(message)
        if kind == "SystemMessage":
            rendered = self._system(message)
        elif kind == "AssistantMessage":
            rendered = self._assistant(message)
        elif kind == "UserMessage":
            rendered = self._user(message)
        elif kind == "ResultMessage":
            rendered = self._result(message)
        else:
            rendered = ""
        self.dashboard_events.emit(UsageEvent(inp=self.usage["total_input_tokens"], out=self.usage["total_output_tokens"], tool_calls=self.tool_calls))
        return rendered

    def _system(self, message: Any) -> str:
        subtype = get_field(message, "subtype", "")
        if subtype == "thinking_tokens":
            return ""
        data = get_field(message, "data", {})
        session = data.get("session_id") if isinstance(data, dict) else ""
        return f"[cc-system] subtype={subtype} session={session}\n"

    def _assistant(self, message: Any) -> str:
        self._add_usage(get_field(message, "usage"))
        lines: list[str] = []
        if get_field(message, "parent_tool_use_id") is None:
            # One Claude response may arrive as multiple messages with the same ID.
            assistant_id = get_field(message, "message_id") or get_field(message, "uuid")
            if not assistant_id or assistant_id not in self._seen_assistant_ids:
                if assistant_id:
                    self._seen_assistant_ids.add(str(assistant_id))
                self.turns += 1
                lines.append(f"\n[agent] === model response {self.turns} ===\n")
        for block in get_field(message, "content", []) or []:
            block_kind = _kind(block)
            if block_kind == "TextBlock":
                text = str(get_field(block, "text", "")).strip()
                if text:
                    lines.append(f"[claude] {text}\n")
                    self.dashboard_events.emit(TranscriptEvent({"type": "text", "text": text}))
            elif block_kind == "ThinkingBlock":
                thinking = str(get_field(block, "thinking", "")).strip()
                if thinking:
                    lines.append(f"[claude-thinking] {thinking}\n")
                    self.dashboard_events.emit(TranscriptEvent({"type": "thinking", "text": thinking}))
            elif block_kind == "ToolUseBlock":
                tool_id = str(get_field(block, "id", ""))
                name = strip_mcp_prefix(str(get_field(block, "name", "tool")))
                self.tool_names[tool_id] = name
                tool_input = get_field(block, "input", {}) or {}
                lines.append(f"[tool->] {name}: {short_json(tool_input, limit=500)}\n")
                self.dashboard_events.emit(TranscriptEvent({"type": "tool_call", "tool": name, "args": tool_input}))
            elif block_kind == "ToolResultBlock":
                lines.append(self._tool_result(block))
        if assistant_error := get_field(message, "error"):
            lines.append(f"[cc-assistant-error] {assistant_error}\n")
        return "".join(lines)

    def _user(self, message: Any) -> str:
        tool_use_id = get_field(message, "parent_tool_use_id")
        content = get_field(message, "content", "")
        if tool_use_id:
            return self._tool_result_content(content, tool_use_id=str(tool_use_id))
        if isinstance(content, list):
            return "".join(self._tool_result(block) for block in content if _kind(block) == "ToolResultBlock")
        return ""

    def _tool_result(self, block: Any, *, tool_use_id: str | None = None) -> str:
        return self._tool_result_content(
            get_field(block, "content", ""), tool_use_id=tool_use_id or str(get_field(block, "tool_use_id", "")), is_error=get_field(block, "is_error")
        )

    def _tool_result_content(self, content: Any, *, tool_use_id: str, is_error: Any = None) -> str:
        self.tool_calls += 1
        name = self.tool_names.get(tool_use_id, "tool_result")
        summary: dict[str, Any] = {"size": payload_size(content)}
        image_count = content_image_count(content)
        if image_count:
            summary["images"] = image_count
        if is_error:
            summary["is_error"] = bool(is_error)
        self.dashboard_events.emit(TranscriptEvent({"type": "tool_result", "tool": name, "result": {**summary, "is_error": bool(is_error)}}))
        return f"[tool<-] {name}: {json.dumps(summary, ensure_ascii=False)}\n"

    def _result(self, message: Any) -> str:
        if usage := get_field(message, "usage"):
            self._set_usage(usage)
        if cost := get_field(message, "total_cost_usd"):
            self.total_cost_usd = float(cost)
        suppress = self.suppress_next_result_error
        self.suppress_next_result_error = False
        if get_field(message, "is_error", False) and not suppress:
            self.error = f"Claude Agent SDK result {get_field(message, 'subtype', 'error')}"

        parts = ["[cc-result]", str(get_field(message, "subtype", ""))]
        if duration_ms := get_field(message, "duration_ms"):
            parts.append(f"duration={duration_ms / 1000:.1f}s")
        if self.total_cost_usd is not None:
            parts.append(f"cost=${self.total_cost_usd:.4f}")
        if result := str(get_field(message, "result", "") or ""):
            parts.append(f"result_size={len(result)}")
        usage_line = (
            f"\n[usage] in={self.usage['total_input_tokens']} "
            f"cache_create={self.usage['total_cache_creation_input_tokens']} "
            f"cache_read={self.usage['total_cache_read_input_tokens']} "
            f"out={self.usage['total_output_tokens']} tool_calls={self.tool_calls}"
        )
        return " ".join(part for part in parts if part) + usage_line + "\n"

    def _add_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        self.usage["total_input_tokens"] += int(usage.get("input_tokens") or 0)
        self.usage["total_output_tokens"] += int(usage.get("output_tokens") or 0)
        self.usage["total_cache_creation_input_tokens"] += int(usage.get("cache_creation_input_tokens") or 0)
        self.usage["total_cache_read_input_tokens"] += int(usage.get("cache_read_input_tokens") or 0)

    def _set_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        self.usage = {
            "total_input_tokens": int(usage.get("input_tokens") or 0),
            "total_output_tokens": int(usage.get("output_tokens") or 0),
            "total_cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
            "total_cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
        }


# Tool bridge (HarnessVLA registry -> SDK MCP server)


def build_harnessvla_server(sdk: Any, *, toolkit: Toolkit, on_tool_result: Callable[[str, ToolResult], None] | None = None, run_id: str | None = None) -> Any:
    sdk_tools = []
    for declaration in toolkit.list_tools():
        name = declaration.name
        description = declaration.description
        input_schema = substitute(declaration.input_schema)

        async def run_tool(args: dict[str, Any], *, tool_name: str = name) -> dict[str, Any]:
            arguments = args or {}
            if run_id is None:
                result = await execute_tool(toolkit, tool_name, arguments)
                if on_tool_result is not None:
                    on_tool_result(tool_name, result)
                return tool_result_to_mcp(result)
            try:
                metadata = sdk_mcp_server["instance"].request_context.meta
            except LookupError:
                metadata = None
            return await run_captured_tool(
                toolkit, tool_name, arguments, run_id, getattr(metadata, "claudecode/toolUseId", None), on_tool_result=on_tool_result
            )

        run_tool.__name__ = f"harnessvla_{name}"
        sdk_tools.append(sdk.tool(name, description, input_schema)(run_tool))

    sdk_mcp_server = sdk.create_sdk_mcp_server(name="harnessvla", version="0.1.0", tools=sdk_tools)
    return sdk_mcp_server


async def run_captured_tool(
    toolkit: Toolkit,
    name: str,
    arguments: dict[str, Any],
    run_id: str,
    tool_use_id: str | None,
    *,
    on_tool_result: Callable[[str, ToolResult], None] | None = None,
) -> dict[str, Any]:
    state = toolkit.state
    source_ids = {"claude.run_id": run_id}
    if isinstance(tool_use_id, str) and tool_use_id:
        source_ids["claude.tool_use_id"] = tool_use_id
        planner_missing = MissingInfo("pending", "Waiting for Claude trace import.")
    else:
        planner_missing = MissingInfo("not_exposed", "Claude did not provide a tool use ID.")
    tool_id = state.register_tool_call(
        planner_id=None,
        origin="unknown",
        name=name,
        arguments=Payload("mcp.tool_args", arguments, completeness="complete"),
        source_ids=source_ids,
        missing={
            "planner_id": planner_missing,
            "raw_result": MissingInfo("pending", "Waiting for execution."),
            "feedback": MissingInfo("pending", "Waiting for the Claude SDK tool result."),
        },
    )
    capture = ToolCallCapture(state, tool_id)
    try:
        with capture.bind():
            result = await execute_tool(toolkit, name, arguments)
        if on_tool_result is not None:
            on_tool_result(name, result)
        if not capture.finished:
            capture.finish("failed", str(result.data.get("error", "")))
        feedback = tool_result_to_mcp(result)
    except BaseException as exception:
        if not capture.finished:
            capture.finish(
                "cancelled" if isinstance(exception, (asyncio.CancelledError, KeyboardInterrupt)) else "failed", f"{type(exception).__name__}: {exception}"
            )
        state.update_tool_call(tool_id, missing={"feedback": MissingInfo("not_recorded", "Claude SDK tool handler did not return feedback.")})
        raise
    state.update_tool_call(
        tool_id,
        feedback=Payload(
            "claude.sdk_tool_result",
            feedback,
            completeness="complete",
            base64_paths={f"/content/{i}/data": "" for i, block in enumerate(feedback["content"]) if block["type"] == "image"},
        ),
        missing={"feedback": None},
    )
    return feedback


def tool_result_to_mcp(result: ToolResult) -> dict[str, Any]:
    """按 Claude SDK 格式返回工具数据和图像。"""
    response: dict[str, Any] = {"content": mcp_result(result)["content"]}
    if result.is_error:
        response["is_error"] = True
    return response


# Utilities


def _kind(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("type") or value.get("kind") or "")
    return value.__class__.__name__


def message_to_json(message: Any) -> dict[str, Any]:
    if isinstance(message, dict) or dataclasses.is_dataclass(message):
        data = message
    elif hasattr(message, "__dict__"):
        data = vars(message)
    else:
        data = {"value": repr(message)}
    return {"type": _kind(message), **jsonable(data)}


def payload_size(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(value, ensure_ascii=False, default=str))


def content_image_count(value: Any) -> int:
    if isinstance(value, list):
        count = 0
        for item in value:
            if isinstance(item, dict) and item.get("type") == "image":
                count += 1
        return count
    text = str(value)
    return text.count("'type': 'image'") + text.count('"type": "image"')
