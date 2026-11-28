# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过模型 API 运行 Agent 循环，处理模型消息、工具调用、预算和反馈。"""

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, nullcontext
from functools import partial
from typing import Any
from uuid import uuid4
from jsonschema import Draft202012Validator
from pydantic_ai import (
    Agent,
    BinaryContent,
    CallToolsNode,
    CancellationToken,
    EnqueuedMessagesEvent,
    FunctionToolset,
    ModelRequestNode,
    ModelRetry,
    ModelSettings,
    PartEndEvent,
    RunCancelled,
    RunContext,
    RunUsage,
    StructuredDict,
    TextPart,
    ThinkingPart,
    Tool,
    ToolCallPart,
    ToolOutput,
    ToolReturn,
    UsageLimits,
)
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.capabilities import AbstractCapability, Thinking, on_event
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, WrapRunHandler
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import ModelMessage, UserContent, UserPromptPart
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.run import AgentRun, AgentRunResult
from pydantic_ai_harness.compaction import SlidingWindowCompaction
from harnessvla.dashboard.dashboard_events import DashboardEventSink, TranscriptEvent, UsageEvent
from harnessvla.dashboard.planner_control import PlannerInteractionControl
from harnessvla.dashboard.planner_interaction import DashboardInteractionPort, DashboardMessage
from harnessvla.planner.planner_interface import Planner, PlannerResult, cancel_and_wait, execute_tool, wait_for_cleanup
from harnessvla.planner_prompts.render_environment_context import api_planner_instructions, render_environment_context
from harnessvla.session.env_capture import current_tool_call
from harnessvla.session.planner_capture import CapturingModel, sdk_payload
from harnessvla.tools.schedule_planner_tools import Toolkit, ToolLimitExceeded, ToolResult
from harnessvla.utils.run_logging import get_logger
from harnessvla.utils.substitute_template_variables import substitute

logger = get_logger("api")


def is_response_truncation(exc: UnexpectedModelBehavior) -> bool:
    """识别 SDK 因输出预算耗尽而未返回有效内容的错误。"""
    message = str(exc).lower()
    return "token limit" in message and "before any response was generated" in message


class ApiAgentLoop(Planner):
    """使用原生 Agent 和 Harness 实现规划循环。"""

    def __init__(
        self,
        *,
        model: Model,
        dashboard_events: DashboardEventSink,
        max_tokens: int = 8192,
        reasoning_effort: str = "none",
        no_images: bool = False,
        timeout_s: float = 1200,
        interactive: bool = False,
    ) -> None:
        self.model = model
        self.dashboard_events = dashboard_events
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.no_images = no_images
        self.timeout_s = timeout_s
        self.interactive = interactive

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue=None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        """运行规划会话并返回对话记录。"""
        try:
            return asyncio.run(self._solve(system_prompt, user_message, toolkit, max_turns, dashboard_interaction))
        finally:
            toolkit.set_tool_budget(None)

    async def _solve(
        self, system_prompt: str, user_message: str, toolkit: Toolkit, max_turns: int, interaction: DashboardInteractionPort | None
    ) -> PlannerResult:
        toolkit.set_tool_budget(max_turns)
        conversation_id = uuid4().hex
        try:
            state = toolkit.state
        except RuntimeError:
            state = None
        capture = CapturingModel(self.model, state, conversation_id) if state is not None and state.get_task() is not None else None
        conversation_adapter = HarnessToolkit(toolkit, dashboard_events=self.dashboard_events, no_images=self.no_images, capture=capture)
        session = ApiPlannerSession(conversation_adapter, conversation_id, interactive=self.interactive)
        agent = Agent(
            capture if capture is not None else self.model,
            name="harnessvla_api",
            system_prompt=(api_planner_instructions, system_prompt),
            output_type=conversation_adapter.output_types,
            toolsets=[conversation_adapter],
            # Accepted finish skips sibling tool calls in the same response.
            end_strategy="early",
            # Finish refusals consume tool budget too.
            retries={"output": max_turns},
            model_settings=build_model_settings(self.model, self.max_tokens, self.reasoning_effort),
            capabilities=[
                SlidingWindowCompaction(max_messages=80, max_fraction=0.8, keep_messages=40),
                Thinking(False if self.reasoning_effort == "none" else self.reasoning_effort),
                session,
            ],
        )
        if interaction is not None:
            session.control = PlannerInteractionControl(
                interaction=interaction,
                cancel_active_and_wait=conversation_adapter.cancel_active_and_wait,
                resume_calls=toolkit.resume_calls,
                emit_user=session.emit_user,
                emit_initial_user=lambda: session.emit_user(user_message),
                defer_message_ack=True,
                submit_while_busy=True,
            )
        try:
            await asyncio.wait_for(session.run(ConversationAgent(agent), user_message), timeout=None if self.interactive else self.timeout_s)
        except asyncio.TimeoutError:
            session.stop_reason = "timeout"
            session.error = f"planner timed out after {self.timeout_s:g}s"
        except ToolLimitExceeded as exc:
            session.stop_reason = "tool_limit"
            session.error = None
            logger.info("%s", exc)
        except Exception as exc:
            session.stop_reason = "planner_error"
            if isinstance(exc, UnexpectedModelBehavior) and is_response_truncation(exc):
                session.error = f"planner response truncated (length): {exc}"
                logger.warning("%s", session.error)
            else:
                session.error = f"{type(exc).__name__}: {exc}"
                logger.exception("Harness planner failed")
        finally:
            session.emit_usage()
        return PlannerResult(
            finish_result=conversation_adapter.finish_result,
            messages=conversation_adapter.messages,
            stats={
                "total_input_tokens": session.usage.input_tokens,
                "total_output_tokens": session.usage.output_tokens,
                "total_cached_input_tokens": session.usage.cache_read_tokens,
                "turns_used": toolkit.tool_calls_used,
                "tool_calls": conversation_adapter.tool_calls,
            },
            error=session.error,
            stop_reason=session.stop_reason,
        )


def build_model_settings(model: Model, max_tokens: int, reasoning_effort: str | None = None) -> ModelSettings:
    """配置并行工具调用和提示词缓存。"""
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.profiles.openai import OPENAI_REASONING_EFFORT_MAP

    if isinstance(model, AnthropicModel):
        return AnthropicModelSettings(
            max_tokens=max_tokens,
            parallel_tool_calls=True,
            anthropic_cache_instructions=True,
            anthropic_cache_tool_definitions=True,
            anthropic_cache_messages=True,
        )
    if isinstance(model, OpenAIChatModel) and reasoning_effort is not None:
        return OpenAIChatModelSettings(
            max_tokens=max_tokens, parallel_tool_calls=True, openai_reasoning_effort=OPENAI_REASONING_EFFORT_MAP.get(reasoning_effort, reasoning_effort)
        )
    return ModelSettings(max_tokens=max_tokens, parallel_tool_calls=True)


class ConversationAgent(WrapperAgent):
    """保留失败或取消前已完成的操作记录。"""

    def __init__(self, agent: Agent) -> None:
        super().__init__(agent)
        self.history: list[ModelMessage] | None = None

    @asynccontextmanager
    async def iter(
        self, user_prompt: str | Sequence[UserContent] | None = None, *, message_history: Sequence[ModelMessage] | None = None, **kwargs: Any
    ) -> AsyncIterator[AgentRun]:
        run: AgentRun | None = None
        try:
            async with self.wrapped.iter(user_prompt, message_history=(self.history if self.history is not None else message_history), **kwargs) as run:
                yield run
        finally:
            # Read after the SDK exits so cancellation cleanup is included.
            if run is not None:
                self.history = run.all_messages()


class ToolReturnImage(BinaryContent):
    """计算工具结果大小时用文件引用表示图像。"""

    def __repr__(self) -> str:
        return f"See file {self.identifier}."


class HarnessToolkit(FunctionToolset):
    """公开工具集和只读图像读取接口。"""

    def __init__(self, toolkit: Toolkit, *, dashboard_events: DashboardEventSink, no_images: bool, capture: CapturingModel | None = None) -> None:
        super().__init__(id="harnessvla")
        self.toolkit = toolkit
        self.dashboard_events = dashboard_events
        self.no_images = no_images
        self.capture = capture
        self.finish_result: dict[str, Any] | None = None
        self.tool_calls = 0
        self.messages: list[dict[str, Any]] = []
        self.stopping = threading.Event()
        self.validators: dict[str, Draft202012Validator] = {}
        self.output_types: list[Any] = [str]
        self.add_tool(Tool(self.read_image, takes_ctx=True, sequential=True))
        for declaration in toolkit.list_tools():
            spec = {"name": declaration.name, "description": declaration.description, "input_schema": substitute(declaration.input_schema)}
            name = declaration.name
            self.validators[name] = Draft202012Validator(spec["input_schema"])
            if name == "finish":
                # Eager annotations bind this toolkit's schema to the output
                # function. Keep this module free of postponed annotations.
                finish_arguments_type = StructuredDict(spec["input_schema"], name="FinishArguments")

                async def finish(ctx: RunContext, arguments: finish_arguments_type) -> dict[str, Any]:
                    with self.capture.tool(ctx) if self.capture else nullcontext():
                        result = await self.execute("finish", arguments, ctx)
                        if not result.data.get("_finish"):
                            raise ModelRetry(self._text(result))
                        self.finish_result = result.to_dict()
                        if self.capture is not None:
                            self.capture.feedback(ctx, "json", self.finish_result)
                        return self.finish_result

                self.output_types.append(ToolOutput(finish, name="finish", description=spec.get("description")))
            else:
                self.add_tool(
                    Tool.from_schema(partial(self.call, name), name=name, description=spec.get("description"), json_schema=spec["input_schema"], takes_ctx=True)
                )

    async def read_image(self, ctx: RunContext, name: str, step: int = -1) -> ToolReturn:
        """按产物名称和步骤读取图像，-1 表示最新步骤。"""
        with self.capture.tool(ctx) if self.capture else nullcontext():
            self._record_call("read_image", {"name": name, "step": step}, ctx)
            worker = asyncio.create_task(asyncio.to_thread(self._read_image, name, step))
            try:
                result = await asyncio.shield(worker)
            except asyncio.CancelledError:
                await wait_for_cleanup(worker)
                raise
            self._record_result("read_image", ctx, json.dumps(result.return_value))
            if self.capture is not None:
                self.capture.feedback(ctx, "pydantic_ai.tool_return", result)
            return result

    def _read_image(self, name: str, step: int) -> ToolReturn:
        """解析步骤图像，将读取错误返回给模型。"""
        capture = current_tool_call.get()
        try:
            with self.toolkit.tool_operation(readonly=True):
                if capture is not None:
                    capture.start()
                state = self.toolkit.state
                record = state.get(step)
                path = state.artifact_path(name, step=record.step_idx)
                if name not in record.artifacts or not path.is_file():
                    raise FileNotFoundError(f"image artifact {name!r} is not available at step {step}")
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    raise ValueError(f"artifact {name!r} is not an image")
                metadata = {"artifact": name, "step": record.step_idx}
                if self.no_images:
                    result = ToolReturn(return_value={**metadata, "notice": "Image omitted: --no-images is enabled."})
                else:
                    image = BinaryContent(
                        data=state.load_bytes(name, step=record.step_idx),
                        media_type=("image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"),
                    )
                    result = ToolReturn(return_value=metadata, content=[image])
        except Exception as exception:
            result = ToolReturn(return_value={"error": str(exception)})
        if capture is not None:
            capture.result(sdk_payload("pydantic_ai.tool_return", result))
            capture.finish("failed" if "error" in result.return_value else "completed")
        return result

    async def execute(self, name: str, arguments: dict[str, Any], ctx: RunContext) -> ToolResult:
        """校验并执行物理操作，保持取消过程的资源归属。"""
        error = next(self.validators[name].iter_errors(arguments), None)
        if error is not None:
            raise ModelRetry(f"Invalid arguments for {name}: {error.message}")
        self._record_call(name, arguments, ctx)
        try:
            result = await execute_tool(self.toolkit, name, arguments)
        except asyncio.CancelledError:
            self.stopping.set()
            raise
        self._record_result(name, ctx, self._text(result))
        if self.stopping.is_set():
            # End inside CallToolsNode so the SDK records an interrupted batch
            # before it can consume queued messages in the next request node.
            ctx.cancel()
            raise asyncio.CancelledError
        return result

    def _record_call(self, name: str, arguments: dict[str, Any], ctx: RunContext) -> None:
        if self.stopping.is_set():
            # Toolkit draining can finish before Dashboard sends its token.
            # Mark this as application cancellation so the SDK raises RunCancelled.
            ctx.cancel()
            raise asyncio.CancelledError
        self.dashboard_events.emit(TranscriptEvent({"type": "tool_call", "tool": name, "args": arguments}))
        self.tool_calls += 1

    def _record_result(self, name: str, ctx: RunContext, text: str) -> None:
        self.messages.append({"role": "tool", "name": name, "tool_call_id": ctx.tool_call_id, "content": text})
        self.dashboard_events.emit(TranscriptEvent({"type": "tool_result", "tool": name, "result": text}))

    async def call(self, name: str, ctx: RunContext, /, **arguments: Any) -> ToolReturn:
        """返回工具的原生多模态结果。"""
        with self.capture.tool(ctx) if self.capture else nullcontext():
            result = await self.execute(name, arguments, ctx)
            content: list[str | BinaryContent] = [result.to_text()]
            for image in result.images:
                content.append("[Image omitted: --no-images is enabled.]" if self.no_images else ToolReturnImage(data=image, media_type="image/png"))
            result = ToolReturn(return_value=content)
            if self.capture is not None:
                self.capture.feedback(ctx, "pydantic_ai.tool_return", result)
            return result

    def cancel_active_and_wait(self) -> None:
        """停止接收新工具调用后取消物理操作。"""
        self.stopping.set()
        self.toolkit.cancel_active_and_wait()

    @staticmethod
    def _text(result: ToolResult) -> str:
        return result.to_text()


class ApiPlannerSession(AbstractCapability):
    """跟踪运行生命周期，连接 Dashboard 输入和事件。"""

    def __init__(self, toolkit: HarnessToolkit, conversation_id: str, *, interactive: bool = False) -> None:
        self.toolkit = toolkit
        self.conversation_id = conversation_id
        self.limits = UsageLimits(request_limit=None)
        self.usage = RunUsage()
        self.interactive = interactive
        self.error: str | None = None
        self.stop_reason = "model_output"
        self.control: PlannerInteractionControl | None = None
        self.inbox: asyncio.Queue[DashboardMessage] = asyncio.Queue()
        self.enqueued: dict[str, DashboardMessage] = {}
        self.run_done = asyncio.Event()
        self.run_done.set()
        self.cancellation: CancellationToken | None = None
        self.completions = 0

    async def wrap_run(self, ctx: RunContext, *, handler: WrapRunHandler) -> AgentRunResult:
        if self.toolkit.finish_result is not None:
            raise UserError("The task has finished. Use /exit to close the session.")
        self.toolkit.toolkit.resume_calls()
        self.toolkit.stopping.clear()
        if self.interactive and ctx.prompt:
            self.emit_user(ctx.prompt)
        try:
            result = await handler()
            self.error = None
            self.stop_reason = "finish" if self.toolkit.finish_result is not None else "model_output"
            return result
        except ToolLimitExceeded:
            # The native CLI catches run exceptions before _solve can see them.
            self.stop_reason = "tool_limit"
            self.error = None
            raise
        except RunCancelled:
            self.stop_reason = "cancelled"
            self.error = None
            raise
        except Exception as exception:
            self.stop_reason = "planner_error"
            if isinstance(exception, UnexpectedModelBehavior) and is_response_truncation(exception):
                self.error = f"planner response truncated (length): {exception}"
            else:
                self.error = f"{type(exception).__name__}: {exception}"
            raise
        finally:
            # clai also keeps its own per-run usage for /usage. Observe it without
            # replacing the SDK's counters, including failed/interrupted runs.
            self.usage.incr(ctx.usage)
            self.emit_usage()
            if self.toolkit.capture is not None:
                self.toolkit.capture.settle(ctx.run_id, "SDK run ended before dispatch.")

    async def before_model_request(self, ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        if self.toolkit.toolkit.tool_limit_reached:
            message = "HarnessVLA tool-call budget exhausted."
            if self.interactive:
                message += " Use /exit to close the session."
            raise ToolLimitExceeded(message)
        if self.toolkit.capture is not None:
            self.toolkit.capture.before_request(ctx)
        return request_context

    async def before_node_run(self, ctx: RunContext, *, node: AgentNode) -> AgentNode:
        if self.toolkit.stopping.is_set():
            # Dashboard drains physical calls before awaiting the SDK interrupt.
            # Do not deliver queued input during that drain.
            ctx.cancel()
            return node
        if not isinstance(node, ModelRequestNode):
            return node
        if not ctx.messages and ctx.prompt:
            # The SDK puts the task last. Keep it with the context during compaction.
            parts = list(node.request.parts)
            parts.insert(-1, UserPromptPart(render_environment_context()))
            node.request.parts = parts
        while not self.inbox.empty():
            submission = self.inbox.get_nowait()
            enqueue_id = ctx.enqueue(submission.text)
            if enqueue_id is not None:
                self.enqueued[enqueue_id] = submission
                self.completions += 1
        return node

    async def after_node_run(self, ctx: RunContext, *, node: AgentNode, result: NodeResult) -> NodeResult:
        if isinstance(node, ModelRequestNode) and isinstance(result, CallToolsNode):
            # Retain completed turns even when request history is later compacted.
            content: list[dict[str, Any]] = []
            for part in result.model_response.parts:
                if isinstance(part, TextPart) and part.content:
                    content.append({"type": "text", "text": part.content})
                elif isinstance(part, ThinkingPart) and part.content:
                    content.append({"type": "thinking", "thinking": part.content})
                elif isinstance(part, ToolCallPart):
                    content.append({"type": "tool_use", "id": part.tool_call_id, "name": part.tool_name, "input": part.args_as_dict()})
            self.toolkit.messages.append({"role": "assistant", "content": content})
        if isinstance(node, CallToolsNode) and self.toolkit.capture is not None:
            self.toolkit.capture.settle(ctx.run_id, "SDK rejected the call or skipped it after final output.", ctx.run_step)
        if isinstance(node, (ModelRequestNode, CallToolsNode)):
            self.emit_usage(self.usage + ctx.usage)
        return result

    @on_event(EnqueuedMessagesEvent)
    async def acknowledge_enqueued(self, ctx: RunContext, event: EnqueuedMessagesEvent) -> None:
        submission = self.enqueued.pop(event.enqueue_id, None)
        if submission is not None and self.control is not None:
            if self.toolkit.stopping.is_set():
                self.control.message_discarded(submission.message_id)
            else:
                self.control.message_started(submission.message_id, submission.text)

    @on_event(PartEndEvent)
    async def emit_part(self, ctx: RunContext, event: PartEndEvent) -> None:
        part = event.part
        if not isinstance(part, (TextPart, ThinkingPart)) or not part.content:
            return
        kind = "thinking" if isinstance(part, ThinkingPart) else "text"
        self.toolkit.dashboard_events.emit(TranscriptEvent({"type": kind, "text": part.content}))
        if not self.interactive:
            logger.info("[%s] %s", kind, part.content)

    def emit_user(self, text: str) -> None:
        self.toolkit.messages.append({"role": "user", "content": text})
        self.toolkit.dashboard_events.emit(TranscriptEvent({"type": "user", "text": text}))

    def emit_usage(self, usage: RunUsage | None = None) -> None:
        if usage is None:
            usage = self.usage
        self.toolkit.dashboard_events.emit(UsageEvent(inp=usage.input_tokens, out=usage.output_tokens, tool_calls=self.toolkit.tool_calls))

    async def submit(self, message: DashboardMessage) -> int:
        self.inbox.put_nowait(message)
        return 1

    async def interrupt(self) -> int:
        """丢弃未启动请求，取消并等待当前运行结束。"""
        discarded = self.inbox.qsize()
        while not self.inbox.empty():
            submission = self.inbox.get_nowait()
            if self.control is not None:
                self.control.message_discarded(submission.message_id)
        if self.cancellation is not None:
            self.cancellation.cancel()
            await self.run_done.wait()
        # The run accounts for its own completion and SDK-enqueued messages.
        # Only submissions that never entered it need to be subtracted here.
        return discarded

    async def run_cli(self, agent: ConversationAgent, prompt: str) -> None:
        """运行预设任务，再将对话历史交给原生 CLI。"""
        from rich.console import Console

        console = Console()
        console.print("Task context:\n" + prompt, markup=False, highlight=False)
        console.print("Starting the task. You can enter follow-up instructions after it responds, or use /exit to close.", markup=False)
        with console.status("Running task…"):
            result = await agent.run(prompt, conversation_id=self.conversation_id, usage_limits=self.limits)
        console.print(result.output, markup=False, highlight=False)
        await agent.to_cli(prog_name="harnessvla", message_history=result.all_messages(), usage_limits=self.limits)

    async def run(self, agent: ConversationAgent, prompt: str) -> None:
        tasks: list[asyncio.Task] = []
        try:
            if self.interactive:
                await self.run_cli(agent, prompt)
                return
            if self.control is None:
                self.emit_user(prompt)
                await self._run_conversation(agent, prompt)
                return
            await self.control.start()
            tasks = [asyncio.create_task(self.control.run(self)), asyncio.create_task(self._run_conversation(agent, prompt))]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                await task
        finally:
            if self.control is not None:
                self.control.end()
            # Stop new physical work before cancelling the SDK task. Toolkit
            # cancellation is cooperative, and must finish before solve returns.
            self.toolkit.stopping.set()
            if self.cancellation is not None:
                self.cancellation.cancel()
            await cancel_and_wait(self.toolkit.cancel_active_and_wait)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_conversation(self, agent: ConversationAgent, prompt: str) -> None:
        """运行 SDK 会话，并在同一会话中等待追加输入。"""
        while True:
            self.cancellation = CancellationToken()
            self.run_done.clear()
            self.completions = 1
            try:
                await agent.run(prompt, usage_limits=self.limits, conversation_id=self.conversation_id, cancellation_token=self.cancellation)
            except RunCancelled:
                self.stop_reason = "cancelled"
                self.error = None
            finally:
                self.cancellation = None
                self.run_done.set()
                if self.control is not None:
                    for pending in self.enqueued.values():
                        self.control.message_discarded(pending.message_id)
                self.enqueued.clear()
            if self.toolkit.finish_result is not None or self.control is None:
                return
            if self.toolkit.toolkit.tool_limit_reached:
                self.stop_reason = "tool_limit"
                return
            for _ in range(self.completions):
                # run_done already released interrupt(); wait for its input
                # cleanup before consuming the next conversation submission.
                await self.control.complete(self, wait_for_interrupt=True)
            submission = await self.inbox.get()
            self.control.message_started(submission.message_id, submission.text)
            prompt = submission.text
