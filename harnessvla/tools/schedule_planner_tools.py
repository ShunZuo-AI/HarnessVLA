# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""工具集合与调度核心，注册工具、控制并发和预算、执行工具、取消任务并记录状态。"""

from __future__ import annotations
import json
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from pydantic import ValidationError
from harnessvla.dashboard.dashboard_events import DashboardEventSink, StepRecordEvent
from harnessvla.session import Payload
from harnessvla.session.env_capture import current_tool_call
from harnessvla.tools.declare_planner_tools import Tool, ToolResult, iter_tools
from harnessvla.utils.run_logging import get_logger
from harnessvla.utils.substitute_template_variables import substitute

logger = get_logger("toolkit")

if TYPE_CHECKING:
    from harnessvla.memory.task_memory_manager import MemoryManager
    from harnessvla.session import EnvState, StepRecord
    from harnessvla.utils.mcp_servers import McpServerSpec


@dataclass(eq=False)
class ToolOperation:
    readonly: bool
    _condition: threading.Condition
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _cancel_callbacks: list[Callable[[], None]] = field(default_factory=list)
    done: bool = False

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """注册取消回调，已取消时立即执行。"""
        with self._condition:
            already_cancelled = self.cancel_event.is_set()
            if not already_cancelled:
                self._cancel_callbacks.append(callback)
        if already_cancelled:
            callback()
            return lambda: None

        def unregister() -> None:
            with self._condition:
                try:
                    self._cancel_callbacks.remove(callback)
                except ValueError:
                    pass

        return unregister


_current_operation: ContextVar[ToolOperation | None] = ContextVar("_current_operation", default=None)


def current_tool_operation() -> ToolOperation | None:
    """返回当前工具处理函数绑定的调度操作。"""
    return _current_operation.get()


class ToolScheduler:
    """允许只读调用并发，按到达顺序执行互斥调用。"""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.pending: list[ToolOperation] = []
        self.active: set[ToolOperation] = set()
        self.paused = False
        self.closed = False
        self.limit: int | None = None
        self.calls = 0

    def acquire(self, *, readonly: bool) -> ToolOperation:
        with self.condition:
            if self.closed:
                raise ToolCancelled("Toolkit is closed.")
            if self.paused:
                raise ToolCancelled("Tool calls are paused.")
            call = ToolOperation(readonly=readonly, _condition=self.condition)
            self.pending.append(call)
            self.condition.notify_all()
            try:
                while True:
                    if call.cancel_event.is_set():
                        raise ToolCancelled("tool operation interrupted")
                    if self.limit is not None and self.calls >= self.limit:
                        raise ToolLimitExceeded("HarnessVLA tool-call budget exhausted.")
                    exclusive = next((item for item in self.pending if not item.readonly), None)
                    if (readonly and exclusive is None and all(item.readonly for item in self.active)) or (
                        not readonly and not self.active and call is exclusive
                    ):
                        self.pending.remove(call)
                        self.active.add(call)
                        self.calls += 1
                        return call
                    self.condition.wait()
            except BaseException:
                self.pending.remove(call)
                call.done = True
                self.condition.notify_all()
                raise

    def release(self, call: ToolOperation) -> None:
        with self.condition:
            self.active.remove(call)
            call.done = True
            self.condition.notify_all()

    def cancel(self, *, close: bool = False) -> list[ToolOperation]:
        callbacks: list[Callable[[], None]] = []
        with self.condition:
            self.paused = True
            self.closed |= close
            calls = [*self.pending, *self.active]
            for call in calls:
                call.cancel_event.set()
                callbacks.extend(call._cancel_callbacks)
                call._cancel_callbacks.clear()
            self.condition.notify_all()
        for callback in callbacks:
            callback()
        return calls

    def wait(self, calls: list[ToolOperation]) -> None:
        with self.condition:
            self.condition.wait_for(lambda: all(call.done for call in calls))

    def resume(self) -> None:
        with self.condition:
            if self.active or self.pending:
                raise RuntimeError("Wait for tool cleanup before resuming.")
            if not self.closed:
                self.paused = False


class ToolCancelled(Exception):
    """在环境安全取消边界抛出的异常。"""


class ToolLimitExceeded(Exception):
    """表示当前任务已耗尽工具调用预算。"""


class Toolkit:
    """注册公共工具并负责调度执行。"""

    def __init__(self, *, dashboard_events: DashboardEventSink, state: Any = None, memory: "MemoryManager") -> None:
        self._tools: dict[str, Tool] = {}
        self._registered_mcp_servers: set[str] = set()
        self._dashboard_events = dashboard_events
        self._state = state
        self._memory = memory
        self._scheduler = ToolScheduler()
        self._register_common_tools()

    # Registration

    def add_tool(self, tool: Tool, *, replace: bool = False) -> None:
        """注册已绑定工具，替换已有工具须显式声明。"""
        if tool._unbound_method:
            raise TypeError("Register an instance's tool method, not an unbound method")
        if tool.name in self._tools and not replace:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def replace_tool(self, tool: Tool) -> None:
        """替换当前工具集中已注册的同名工具。"""
        if tool.name not in self._tools:
            raise KeyError(tool.name)
        self.add_tool(tool, replace=True)

    def remove_tool(self, name: str) -> None:
        """从当前工具集中移除指定名称的工具。"""
        del self._tools[name]

    def add_tools(self, tools: Iterable[Tool]) -> None:
        """从指定模块、类或实例注册工具。"""
        for tool in tools:
            self.add_tool(tool)

    def add_mcp_servers(self, servers: Sequence["McpServerSpec"]) -> tuple[str, ...]:
        """将外部 MCP 服务工具接入当前工具集。"""
        from harnessvla.tools.mcp_tools import register_mcp_servers

        return register_mcp_servers(self, servers)

    def add_mcp_tools(self, servers: Sequence["McpServerSpec"], *, tools: Mapping[str, Sequence[str]], sync_with_robot: bool | None = None) -> tuple[str, ...]:
        """在机器人代码中显式接入指定外部工具。"""
        from harnessvla.tools.mcp_tools import register_mcp_tools

        return register_mcp_tools(self, servers, tools=tools, sync_with_robot=sync_with_robot)

    def _register_common_tools(self) -> None:
        from harnessvla.tools.shared_planner_tools import CommonTools

        common = CommonTools(memory=self._memory)
        self._memory.check_layout()
        for declaration in iter_tools(common):
            if declaration.name in {"read_text_file", "list_dir"}:
                declaration = replace(declaration, description=declaration.description + self._memory.file_tool_description)
            self.add_tool(declaration)

    # Planner-facing API

    @property
    def memory(self) -> "MemoryManager":
        """返回当前运行的记忆管理器。"""
        return self._memory

    @property
    def state(self) -> EnvState:
        """返回当前运行的产物和步骤存储。"""
        if self._state is None:
            raise RuntimeError("toolkit has no environment state")
        return self._state

    def list_tools(self) -> tuple[Tool, ...]:
        """返回已解析运行时说明的原生工具声明。"""
        return tuple(replace(tool, description=substitute(tool.description)) for tool in self._tools.values())

    def set_tool_budget(self, limit: int | None) -> None:
        """设置任务调用预算，清理后可用 None 取消限制。"""
        if limit is not None and limit < 1:
            raise ValueError("max_turns must be positive")
        with self._scheduler.condition:
            if self._scheduler.active or self._scheduler.pending:
                raise RuntimeError("Wait for tool cleanup before starting a task.")
            self._scheduler.limit = limit
            if limit is not None:
                self._scheduler.calls = 0
                self._scheduler.resume()

    @property
    def tool_calls_used(self) -> int:
        """返回已接收的调用数，包括执行失败的调用。"""
        with self._scheduler.condition:
            return self._scheduler.calls

    @property
    def tool_limit_reached(self) -> bool:
        """判断当前任务是否已停止接收工具调用。"""
        with self._scheduler.condition:
            return self._scheduler.limit is not None and self._scheduler.calls >= self._scheduler.limit

    def wait_for_calls(self) -> None:
        """等待已接收操作完成，不主动取消。"""
        with self._scheduler.condition:
            self._scheduler.condition.wait_for(lambda: not self._scheduler.active and not self._scheduler.pending)

    @contextmanager
    def tool_operation(self, *, readonly: bool) -> Iterator[None]:
        """使用统一预算和取消机制调度适配器工具。"""
        operation = self._scheduler.acquire(readonly=readonly)
        token = _current_operation.set(operation)
        try:
            yield
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """校验参数并调度工具。动作工具执行完毕后，关联同一步的环境观测。"""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        try:
            parameters = tool.args_schema.model_validate(input_dict, strict=True)
        except ValidationError as exception:
            return ToolResult(
                data={"error": f"bad arguments for {name}", "errors": exception.errors(include_url=False, include_context=False, include_input=False)}
            )
        kwargs = {field: getattr(parameters, field) for field in type(parameters).model_fields}
        # 远端工具可以接受额外字段，需要随已校验的参数一起转发。
        kwargs.update(parameters.model_extra or {})

        try:
            operation = self._scheduler.acquire(readonly=tool.readonly)
        except ToolLimitExceeded as exception:
            return ToolResult(data={"error": str(exception), "code": "tool_limit"})
        except ToolCancelled as exception:
            return ToolResult(data={"error": str(exception), "code": "tool_cancelled", "interrupted": True})

        try:
            started_at = time.perf_counter()
            capture = current_tool_call.get()
            token = _current_operation.set(operation)
            try:
                self.raise_if_cancelled()
                if capture is not None:
                    capture.start(action_source=tool.action_source)
                tool_result = tool(**kwargs)
            except TypeError as exception:
                tool_result = ToolResult(data={"error": f"bad arguments for {name}: {exception}", "got": input_dict})
            except ToolCancelled as exception:
                tool_result = ToolResult(data={"error": str(exception), "code": "tool_cancelled", "interrupted": True})
            except Exception as exception:
                logger.exception("Tool %s failed", name)
                tool_result = ToolResult(data={"error": str(exception), "traceback": traceback.format_exc()})
            finally:
                _current_operation.reset(token)

            if capture is not None and capture.started:
                capture.result(
                    Payload(
                        format="harnessvla.tool_result",
                        format_version="1",
                        data={"data": tool_result.data, "images": tool_result.images},
                        completeness="complete",
                    )
                )

            if not tool.readonly:
                tool_result = self.capture_action_feedback(name, input_dict, tool, tool_result, started_at)

            try:
                json.dumps(tool_result.to_dict(), allow_nan=False, default=str)
            except (TypeError, ValueError) as exception:
                tool_result = ToolResult(data={"error": f"Tool result serialization failed: {exception}"}, images=tool_result.images)
            if capture is not None:
                capture.finish(
                    "cancelled" if tool_result.data.get("code") == "tool_cancelled" else "failed" if tool_result.is_error else "completed",
                    str(tool_result.data.get("error", "")),
                )
            return tool_result
        finally:
            self._scheduler.release(operation)

    def capture_action_feedback(self, name: str, input_dict: dict[str, Any], tool: Tool, tool_result: ToolResult, started_at: float) -> ToolResult:
        """动作完成后读取环境反馈，保留工具自身的错误和图像。"""
        elapsed_s = round(time.perf_counter() - started_at, 2)
        result_dict = tool_result.to_dict()
        command = {"action": name, **input_dict}
        record: StepRecord | None = None
        try:
            observed = self.get_env_state(command=command, result=result_dict, elapsed_s=elapsed_s)
        except Exception as exception:
            logger.exception("State capture failed after %s", name)
            tool_result.data["state_capture_error"] = str(exception)
            if not tool_result.is_error:
                tool_result.data["error"] = f"failed to capture state after {name}: {exception}"
            tool_result.data.setdefault("traceback", traceback.format_exc())
        else:
            record = self._state.latest_record()
            if tool_result.is_error:
                for key, value in tool_result.data.items():
                    observed.data.setdefault(key, value)
                observed.data["error"] = tool_result.data["error"]
            elif tool.preserve_result and tool_result.data:
                observed.data.setdefault("tool_result", tool_result.data)
            tool_result = ToolResult(data=observed.data, images=tool_result.images + observed.images)
        if record is not None:
            self._publish_step(record)
        return tool_result

    def _publish_step(self, record: StepRecord) -> None:
        """向 Dashboard 发布环境步骤记录。"""
        self._dashboard_events.emit(StepRecordEvent(record=record, env_state=self._state))

    def get_env_state(self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float) -> ToolResult:
        """采集并返回改变状态的工具产生的观测。"""
        raise NotImplementedError

    # Server lifecycle hooks (overridden by robot toolkits)

    def cancel_active_and_wait(self) -> None:
        """暂停新调用，取消排队和执行中操作并等待清理。"""
        self._scheduler.wait(self._scheduler.cancel())

    def resume_calls(self) -> None:
        """中断操作及工作线程结束后恢复接收调用。"""
        self._scheduler.resume()

    def raise_if_cancelled(self) -> None:
        """在环境定义的安全边界检查取消请求。"""
        with self._scheduler.condition:
            if any(call.cancel_event.is_set() for call in self._scheduler.active):
                raise ToolCancelled("tool operation interrupted")

    def close(self) -> None:
        """关闭调用入口并等待执行结束，再释放子类资源。"""
        self._scheduler.cancel(close=True)
        self.cancel_active_and_wait()

    def exploration_continuation(self, *, explicit: bool = False) -> str | None:
        """在规划器空闲边界返回经规则校验的续接内容。"""
        return None

    def solved(self) -> bool:
        """判断环境是否已报告任务完成。"""
        raise NotImplementedError

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """工具结束后、服务关闭前收集运行指标。"""
        return {}

    def write_recipe(self, recipe_tag: str) -> str | None:
        """为支持回放的机器人写入计划文件。"""
        return None
