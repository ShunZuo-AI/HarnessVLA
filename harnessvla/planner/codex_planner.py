# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""接入 Codex SDK，建立模型会话与 MCP 工具连接，处理工具请求和运行记录。"""

from __future__ import annotations
import asyncio
import contextlib
import json
import os
import queue
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4
import openai_codex
from openai_codex.generated.v2_all import ReasoningEffort
from harnessvla.dashboard.dashboard_events import DashboardEventSink, TranscriptEvent, UsageEvent
from harnessvla.dashboard.planner_control import PlannerInteractionControl
from harnessvla.dashboard.planner_interaction import DashboardInteractionPort, DashboardMessage
from harnessvla.planner.planner_interface import Planner, PlannerResult, strip_mcp_prefix, validate_interaction_channels
from harnessvla.planner.utils.agent_runtime import AgentArtifacts, agent_environment, short_json
from harnessvla.planner.utils.agent_session import run_agent
from harnessvla.planner.utils.read_sdk_fields import get_field, int_field, json_object, jsonable, unwrap
from harnessvla.session.codex_capture import finalize_codex_capture
from harnessvla.tools.schedule_planner_tools import Toolkit
from harnessvla.utils.project_paths_and_devices import get_repo_root

provider_id = "harnessvla_proxy"
provider_env_key = "HARNESSVLA_CODEX_PROVIDER_KEY"

# 沙箱控制模型生成的 shell 命令；read-only 禁止 shell 网络访问。
sandbox_modes = {
    "read-only": openai_codex.Sandbox.read_only,
    "workspace-write": openai_codex.Sandbox.workspace_write,
    "full-access": openai_codex.Sandbox.full_access,
}


# Public backend


class CodexPlanner(Planner):
    """使用 Codex Python SDK 的规划器。"""

    def __init__(
        self,
        *,
        output_dir: str,
        dashboard_events: DashboardEventSink,
        repo_root: str | Path | None = None,
        timeout_s: int = 600,
        extra_dirs: list[str] | None = None,
        output_path: str | Path | None = None,
        model: str | None = None,
        reasoning_effort: str = "none",
        sandbox: str = "full-access",
    ):
        """初始化 Codex SDK 后端。"""
        self._output_dir = str(output_dir)
        self._repo_root = str(repo_root) if repo_root else str(get_repo_root())
        self._timeout_s = timeout_s
        self._extra_dirs = extra_dirs or []
        self._output_path = Path(output_path) if output_path else None
        self._model = model or os.environ.get("CODEX_MODEL", None)
        self._base_url = os.environ.get("CODEX_BASE_URL", None)
        self._api_key = os.environ.get("CODEX_API_KEY", None)
        self._service_tier = os.environ.get("CODEX_SERVICE_TIER", None)
        self._dashboard_events = dashboard_events
        if sandbox not in sandbox_modes:
            raise ValueError(f"unsupported sandbox: {sandbox}")
        self._sandbox = sandbox
        self._thread_options = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": self._repo_root,
            "model": self._model,
            "sandbox": sandbox_modes[sandbox],
        }
        if self._service_tier:
            self._thread_options["service_tier"] = self._service_tier
        self._turn_options = {**self._thread_options, "effort": getattr(ReasoningEffort, reasoning_effort)}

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
        """按提示词运行一轮或多轮 Codex 会话。"""
        validate_interaction_channels(input_queue, dashboard_interaction)
        try:
            capture_state = toolkit.state
        except RuntimeError:
            capture_state = None
        trace_root = capture_state.trajectory_dir / "codex" / uuid4().hex if capture_state is not None and capture_state.get_task() is not None else None
        prompt = f"{system_prompt}\n\n{user_message}" if system_prompt else user_message
        result = None
        try:
            result = asyncio.run(
                self._solve(
                    prompt=prompt, toolkit=toolkit, max_turns=max_turns, interaction=dashboard_interaction, input_queue=input_queue, trace_root=trace_root
                )
            )
            return result
        finally:
            toolkit.set_tool_budget(None)
            if trace_root is not None:
                capture_stats = finalize_codex_capture(capture_state, trace_root)
                if result is not None:
                    result.stats["codex_trace"] = {"sdk_version": openai_codex.__version__, **capture_stats}

    async def _solve(
        self,
        *,
        prompt: str,
        toolkit: Toolkit,
        max_turns: int,
        interaction: DashboardInteractionPort | None,
        input_queue: queue.Queue[str | None] | None,
        trace_root: Path | None = None,
    ) -> PlannerResult:
        """运行 SDK 会话，可接收排队的追加输入。"""
        artifacts = AgentArtifacts("codex_sdk", self._output_path)
        recorder = CodexEventRecorder(dashboard_events=self._dashboard_events)

        def create_session(url, control, emit):
            return CodexSession(
                config=self._build_config(url, trace_root=trace_root),
                thread_options=self._thread_options,
                turn_options=self._turn_options,
                recorder=recorder,
                emit_event=lambda event: emit(message_to_json(event)),
                control=control,
            )

        error = await run_agent(
            prompt=prompt,
            toolkit=toolkit,
            max_turns=max_turns,
            artifacts=artifacts,
            recorder=recorder,
            events=self._dashboard_events,
            create_session=create_session,
            timeout_s=self._timeout_s,
            label="Codex SDK",
            input_queue=input_queue,
            interaction=interaction,
        )
        last_message_path = artifacts.sidecar(".last")
        if recorder.final_response is not None:
            last_message_path.write_text(recorder.final_response)
        return artifacts.result(
            finish_result=recorder.finish_result,
            final_response=recorder.final_response,
            stats={**recorder.stats(), "turns_used": toolkit.tool_calls_used},
            error=error or recorder.error,
            last_message_path=last_message_path,
        )

    def _build_config(self, mcp_url: str, *, trace_root: Path | None = None) -> Any:
        return build_codex_config(
            mcp_url=mcp_url, base_url=self._base_url, api_key=self._api_key, cwd=self._repo_root, sandbox=self._sandbox, trace_root=trace_root
        )


class CodexSession:
    """管理 Codex 对话线程及当前可中断轮次。"""

    def __init__(
        self,
        *,
        config: Any,
        thread_options: dict[str, Any],
        turn_options: dict[str, Any],
        recorder: "CodexEventRecorder",
        emit_event,
        control: PlannerInteractionControl | None,
    ) -> None:
        self._config = config
        self._thread_options = thread_options
        self._turn_options = turn_options
        self._recorder = recorder
        self._emit_event = emit_event
        self._control = control
        self._codex: Any | None = None
        self._thread: Any | None = None
        self._turn: Any | None = None
        self._turn_done: asyncio.Event | None = None
        self._turn_task: asyncio.Task[Any] | None = None
        self._closing = False
        self.error: str | None = None

    async def run(self, prompt: str) -> None:
        self._codex = openai_codex.AsyncCodex(self._config)
        self._thread = await self._codex.thread_start(**self._thread_options)
        await self._submit_text(prompt)
        if self._control is None:
            await asyncio.shield(self._turn_task)
        else:
            await self._control.start()
            await self._control.run(self)

    async def submit(self, message: DashboardMessage) -> int:
        """在同一对话中启动队列中的下一轮请求。"""
        return await self._submit_text(message.text)

    async def _submit_text(self, text: str) -> int:
        if self._closing or self._thread is None:
            raise RuntimeError("Codex conversation is closed")
        if self._turn is not None:
            raise RuntimeError("Cannot submit while a Codex turn is active")
        self._turn = await self._thread.turn(text, **self._turn_options)
        self._turn_done = asyncio.Event()
        self._turn_task = asyncio.create_task(self._consume_turn(self._turn, self._turn_done))
        return 1

    async def interrupt(self) -> int:
        turn = self._turn
        done = self._turn_done
        if turn is None or done is None:
            return 0
        await turn.interrupt()
        try:
            await asyncio.wait_for(done.wait(), timeout=15)
        except asyncio.TimeoutError:
            raise RuntimeError("Codex did not finish the interrupted turn") from None
        # ``_consume_turn`` reports the matching completed turn boundary.
        return 0

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        turn = self._turn
        done = self._turn_done
        if turn is not None and done is not None:
            with contextlib.suppress(Exception):
                await turn.interrupt()
            try:
                await asyncio.wait_for(done.wait(), timeout=15)
            except asyncio.TimeoutError:
                if self._turn_task is not None:
                    self._turn_task.cancel()
        if self._turn_task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._turn_task
        if self._codex is not None:
            with contextlib.suppress(Exception):
                await self._codex.close()

    async def _consume_turn(self, turn: Any, done: asyncio.Event) -> None:
        try:
            async for event in turn.stream():
                self._emit_event(event)
                method = str(get_field(event, "method", ""))
                payload = get_field(event, "payload")

                if method != "turn/completed":
                    continue
                status = _status(get_field(payload, "turn"))
                self._turn = None
                self._turn_done = None
                done.set()
                if self._closing:
                    return
                if status == "failed":
                    self.error = self._recorder.error or "Codex turn failed"
                if self._control is None:
                    return
                if self.error is not None or self._recorder.finish_result is not None:
                    self._control.end()
                else:
                    await self._control.complete(self)
                return
            raise RuntimeError("Codex turn stream ended without turn/completed")
        except Exception as exception:
            self._turn = None
            self._turn_done = None
            done.set()
            self.error = f"{type(exception).__name__}: {exception}"
            if not self._closing and self._control is not None:
                self._control.end()


# Observation layer


@dataclass
class CodexEventRecorder:
    """读取 Codex 事件，输出文本并累计统计。"""

    dashboard_events: DashboardEventSink
    turns: int = 0
    _seen_usage: set[tuple[int, ...]] = field(default_factory=set)
    tool_calls: int = 0
    usage_observed: bool = False
    usage: dict[str, int] = field(
        default_factory=lambda: {"total_input_tokens": 0, "total_cached_input_tokens": 0, "total_output_tokens": 0, "total_reasoning_output_tokens": 0}
    )
    final_response: str | None = None
    finish_result: dict[str, Any] | None = None
    error: str | None = None

    def stats(self) -> dict[str, object]:
        """返回用量计数，区分零用量与缺失用量。"""
        return {"tool_calls": self.tool_calls, "usage_observed": self.usage_observed, **self.usage}

    def observe(self, event: Any) -> str:
        method = str(get_field(event, "method", ""))
        payload = get_field(event, "payload")

        if method in {"thread/started", "turn/started"}:
            return f"[codex-system] {method}\n"
        if method == "item/completed":
            return self._render_item(get_field(payload, "item"))
        if method == "thread/tokenUsage/updated":
            if self._set_usage(get_field(payload, "token_usage")):
                return f"\n[agent] === model response {self.turns} ===\n"
            return ""
        if method == "turn/completed":
            return self._render_turn_completed(get_field(payload, "turn"))
        if "requestApproval" in method:
            return f"[codex-approval] {method}\n"
        if method in {"error", "fatal"}:
            detail = short_json(jsonable(payload), limit=500)
            retrying = bool(get_field(payload, "will_retry", False))
            if not retrying:
                self.error = detail
            label = "Model connection retrying" if retrying else "Model connection failed"
            self.dashboard_events.emit(TranscriptEvent({"type": "text", "text": f"[{label}] {detail}"}))
            return f"[codex-error] {detail}\n"
        return ""

    def _render_item(self, item: Any) -> str:
        item = unwrap(item)
        item_type = str(get_field(item, "type", ""))

        if item_type == "userMessage":
            text = extract_text(get_field(item, "content"))
            return f"\n[codex][user] {text}\n" if text else ""

        if item_type == "agentMessage":
            text = str(get_field(item, "text", "")).strip()
            if not text:
                return ""
            self.final_response = text
            self.dashboard_events.emit(TranscriptEvent({"type": "text", "text": text}))
            return f"\n[codex] {text}\n"

        if item_type == "reasoning":
            text = extract_text(get_field(item, "summary") or get_field(item, "content"))
            if text:
                self.dashboard_events.emit(TranscriptEvent({"type": "thinking", "text": text}))
            return f"[codex-reasoning] {text}\n" if text else ""

        if is_tool_item(item):
            return self.render_tool_call(item, item_type)
        return ""

    def render_tool_call(self, item: Any, item_type: str) -> str:
        """同一次工具调用产生请求与结果两条界面事件，只计一次调用。"""
        self.tool_calls += 1
        if item_type in {"mcpToolCall", "dynamicToolCall"}:
            name = strip_mcp_prefix(str(get_field(item, "tool", item_type)))
            self._maybe_capture_finish(name, item)
        elif item_type == "commandExecution":
            name = str(get_field(item, "command", item_type))
        else:
            name = "fileChange"
        payload = summarise_item(item)
        data = jsonable(item)
        args = data.get("arguments", {}) if isinstance(data, dict) else {}
        self.dashboard_events.emit(TranscriptEvent({"type": "tool_call", "tool": name, "args": args}))
        self.dashboard_events.emit(TranscriptEvent({"type": "tool_result", "tool": name, "result": payload}))
        return f"[tool<-] {name}: {json.dumps(payload, ensure_ascii=False)}\n"

    def _render_turn_completed(self, turn: Any) -> str:
        status = str(get_field(get_field(turn, "status"), "value", get_field(turn, "status", "")))
        duration_ms = get_field(turn, "duration_ms")
        if error := get_field(turn, "error"):
            self.error = str(get_field(error, "message", str(error)))

        parts = ["[codex-result]", status]
        if duration_ms is not None:
            parts.append(f"duration={float(duration_ms) / 1000:.1f}s")
        usage_line = (
            f"\n[usage] in={self.usage['total_input_tokens']} "
            f"cached={self.usage['total_cached_input_tokens']} "
            f"out={self.usage['total_output_tokens']} "
            f"reasoning={self.usage['total_reasoning_output_tokens']} "
            f"tool_calls={self.tool_calls}"
        )
        return " ".join(part for part in parts if part) + usage_line + "\n"

    def _set_usage(self, usage: Any) -> bool:
        """累计已完成的模型响应，包括仅推理或工具响应。"""
        if usage is None:
            return False
        total = get_field(usage, "total", usage)
        updated = {
            "total_input_tokens": int_field(total, "input_tokens"),
            "total_cached_input_tokens": int_field(total, "cached_input_tokens"),
            "total_output_tokens": int_field(total, "output_tokens"),
            "total_reasoning_output_tokens": int_field(total, "reasoning_output_tokens"),
        }
        key = tuple(updated.values())
        if not any(key) or key in self._seen_usage:
            return False
        self._seen_usage.add(key)
        self.usage = updated
        self.usage_observed = True
        self.turns += 1
        self.dashboard_events.emit(UsageEvent(inp=self.usage["total_input_tokens"], out=self.usage["total_output_tokens"], tool_calls=self.tool_calls))
        return True

    def _maybe_capture_finish(self, name: str, item: Any) -> None:
        if self.finish_result is not None:
            return
        if name.lower() != "finish":
            return
        status = _status(item)
        if status and status != "completed":
            return
        if get_field(item, "error") not in (None, ""):
            return
        data = jsonable(item)
        if not isinstance(data, dict):
            return
        result = data.get("result")
        if isinstance(result, dict) and ("isError" in result or "content" in result):
            if result.get("isError") is True:
                return
            content = result.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "text":
                        continue
                    payload = json_object(block.get("text"))
                    if isinstance(payload, dict) and payload.get("_finish") is True:
                        self.finish_result = dict(payload)
                        return
            return
        payload = json_object(result)
        if isinstance(result, dict) or payload is not None:
            if payload is not None and payload.get("_finish") is True:
                self.finish_result = dict(payload)
            return
        args = json_object(data.get("arguments"))
        if isinstance(args, dict):
            self.finish_result = {"_finish": True, **args}


# Codex config overrides


def build_codex_config(
    *, mcp_url: str | None, base_url: str | None, api_key: str | None, cwd: str, sandbox: str = "full-access", trace_root: Path | None = None
) -> Any:
    """构造 Codex 子进程配置，可启用原生轨迹记录。"""
    environment = agent_environment()
    if api_key:
        environment[provider_env_key] = api_key
    if trace_root is not None:
        environment["CODEX_ROLLOUT_TRACE_ROOT"] = str(trace_root.resolve())
    config_overrides = codex_mcp_config_overrides(mcp_url=mcp_url, base_url=base_url, sandbox=sandbox)
    # Project development instructions and skills are excluded from planner context.
    config_overrides.append("project_doc_max_bytes=0")
    disabled_skills = [
        f"{{ path = {json.dumps(str(path.resolve()), ensure_ascii=False)}, enabled = false }}"
        for path in sorted((Path(cwd) / ".agents" / "skills").glob("*/SKILL.md"))
        if path.is_file()
    ]
    if disabled_skills:
        config_overrides.append(f"skills.config=[{', '.join(disabled_skills)}]")
    kwargs: dict[str, Any] = {
        "config_overrides": tuple(config_overrides),
        "cwd": cwd,
        "env": environment,
        # use True to support (namespace tools,
        # web_search, image_generation).
        "experimental_api": True,
    }
    if codex_bin := os.environ.get("CODEX_BIN"):
        kwargs["codex_bin"] = codex_bin
    return openai_codex.CodexConfig(**kwargs)


def run_probe_turn(
    config: Any, *, prompt: str, model: str | None, timeout_s: int, image_bytes: bytes | None = None, output_schema: dict[str, Any] | None = None
) -> str:
    """执行一次无工具 Codex 请求并返回最终文本。"""
    options: dict[str, Any] = {"approval_mode": openai_codex.ApprovalMode.deny_all, "sandbox": openai_codex.Sandbox.read_only}
    if model:
        options["model"] = model
    if service_tier := os.environ.get("CODEX_SERVICE_TIER", None):
        options["service_tier"] = service_tier

    turn_input = prompt
    turn_options = dict(options)
    if image_bytes is not None:
        import base64

        turn_input = [openai_codex.TextInput(prompt), openai_codex.ImageInput("data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii"))]
    if output_schema is not None:
        turn_options["output_schema"] = output_schema

    async def run():
        codex = openai_codex.AsyncCodex(config=config)
        turn = None

        async def request():
            nonlocal turn
            thread = await codex.thread_start(**options)
            turn = await thread.turn(turn_input, **turn_options)
            return await turn.run()

        try:
            return await asyncio.wait_for(request(), timeout=timeout_s)
        except asyncio.TimeoutError:
            if turn is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(turn.interrupt(), timeout=5)
            raise TimeoutError(f"the Codex SDK did not finish within {timeout_s}s.") from None
        finally:
            await codex.close()

    result = asyncio.run(run())
    if result is None:
        raise RuntimeError("the Codex SDK returned no turn result")

    status = str(get_field(result, "status", "") or "")
    if status == "failed":
        error = get_field(result, "error")
        raise RuntimeError(f"Codex turn failed: {get_field(error, 'message', error)}")
    return str(get_field(result, "final_response", "") or "")


def build_probe_config(base_url: str | None = None) -> Any:
    """构造 Codex 连通性探测配置。"""
    return build_codex_config(
        mcp_url=None, base_url=base_url or os.environ.get("CODEX_BASE_URL", None), api_key=os.environ.get("CODEX_API_KEY", None), cwd=str(get_repo_root())
    )


def codex_mcp_config_overrides(*, mcp_url: str | None, base_url: str | None, sandbox: str = "full-access") -> list[str]:
    config: list[tuple[str, Any]] = []
    if mcp_url:
        config.append(("mcp_servers.harnessvla.url", mcp_url))
        # 预先授权本地 MCP 工具，避免每次调用等待审批；不扩大 shell 权限。
        if sandbox != "full-access":
            config.append(("mcp_servers.harnessvla.default_tools_approval_mode", "approve"))
    if base_url:
        normalized = base_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = normalized + "/v1"
        config.extend([
            ("model_provider", provider_id),
            (f"model_providers.{provider_id}.name", provider_id),
            (f"model_providers.{provider_id}.base_url", normalized),
            (f"model_providers.{provider_id}.wire_api", "responses"),
            (f"model_providers.{provider_id}.env_key", provider_env_key),
        ])
    model_context_window = os.environ.get("CODEX_MODEL_CONTEXT_WINDOW", None)
    if model_context_window is not None:
        config.append(("model_context_window", int(model_context_window)))
    auto_compact_token_limit = os.environ.get("CODEX_AUTO_COMPACT_TOKEN_LIMIT", None)
    if auto_compact_token_limit is not None:
        config.append(("model_auto_compact_token_limit", int(auto_compact_token_limit)))
    return [f"{key}={json.dumps(value)}" for key, value in config]


# SDK utilities


def message_to_json(message: Any) -> dict[str, Any]:
    return {"method": get_field(message, "method", ""), "payload": jsonable(get_field(message, "payload"))}


def is_tool_item(item: Any) -> bool:
    return str(get_field(unwrap(item), "type", "")) in {"mcpToolCall", "dynamicToolCall", "commandExecution", "fileChange"}


def _status(item: Any) -> str:
    value = get_field(item, "status", "")
    return str(getattr(value, "value", value))


def summarise_item(item: Any) -> dict[str, Any]:
    data = jsonable(item)
    if not isinstance(data, dict):
        return {"size": payload_size(data)}

    summary: dict[str, Any] = {}
    for key in ("path", "file_path", "filename", "status", "state", "exit_code"):
        value = data.get(key)
        if value not in (None, ""):
            summary[key] = value
    if command := (data.get("command") or data.get("cmd")):
        command_text = str(command)
        if len(command_text) > 200:
            command_text = command_text[:200] + f"...(+{len(command_text) - 200})"
        summary["command"] = command_text
    for key in ("content", "text", "output", "stdout", "stderr", "result"):
        if key in data and data[key] not in (None, ""):
            summary[f"{key}_size"] = payload_size(data[key])

    if not summary:
        summary["keys"] = sorted(key for key in data if key not in {"content", "text", "output"})
    return summary


def extract_text(value: Any) -> str:
    value = unwrap(value)
    if isinstance(value, str):
        text = value.strip()
        if "data:image" in text or ("base64" in text and ("image" in text or "iVBOR" in text)):
            return "<image omitted>"
        return text
    if isinstance(value, list):
        parts = [extract_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    return ""


def payload_size(value: Any) -> int:
    return len(str(value or ""))
