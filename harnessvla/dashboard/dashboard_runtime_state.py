# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""线程安全地维护网页看到的任务、图像、状态与待执行操作。"""

from __future__ import annotations
import json
import re
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
import numpy as np
from jsonschema.exceptions import SchemaError, ValidationError
from jsonschema.validators import validator_for
from harnessvla.dashboard.dashboard_configuration import DashboardSpec, TaskSpec
from harnessvla.dashboard.dashboard_events import DashboardEvent, RunStartedEvent, RuntimeStatusEvent, StepRecordEvent, TranscriptEvent, UsageEvent
from harnessvla.dashboard.planner_interaction import (
    DashboardInteractionError,
    DashboardMessage,
    DashboardMessageConflictError,
    InteractionUnavailableError,
    PlannerActivity,
    UnknownDashboardMessageError,
)
from harnessvla.utils.run_logging import get_logger
from harnessvla.utils.substitute_template_variables import substitute

if TYPE_CHECKING:
    from harnessvla.session import EnvState, StepRecord
    from harnessvla.tools.human_in_the_loop import HumanInTheLoopInput
    from harnessvla.tools.schedule_planner_tools import Toolkit, ToolResult

runtime_statuses = {"pending", "starting", "ready", "failed"}
terminal_run_states = {"succeeded", "failed", "cancelled"}
planner_activities = {"starting", "idle", "busy", "ended"}
InterruptRequestResult = Literal["accepted", "duplicate", "noop"]
InputMode = Literal["command_only", "conversation", "disabled"]
TaskRequest = dict[str, Any]
INTEGER = re.compile(r"-?[0-9]+")
unsafe_slug = re.compile(r"[^A-Za-z0-9_.-]+")

logger = get_logger("dashboard_state")


class PrimitiveArgumentError(ValueError):
    """表示 Dashboard 参数不符合工具参数结构。"""


class PrimitiveConfigError(RuntimeError):
    """表示工具没有可用的 Dashboard 输入结构。"""


def primitive_validator(name: str, schema: Any) -> Any:
    """为有效工具参数结构创建校验类。"""
    if not isinstance(schema, dict):
        raise PrimitiveConfigError(f"primitive {name!r} has no valid input schema")
    validator_type = validator_for(schema)
    try:
        validator_type.check_schema(schema)
    except SchemaError as exception:
        raise PrimitiveConfigError(f"primitive {name!r} has an invalid input schema") from exception
    return validator_type


def validate_primitive_arguments(name: str, arguments: dict[str, Any], schema: Any) -> None:
    """按工具声明校验不可信的 Dashboard 输入。"""
    validator_type = primitive_validator(name, schema)

    try:
        validator_type(schema).validate(arguments)
    except ValidationError as exception:
        location = "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in exception.absolute_path)
        raise PrimitiveArgumentError(f"invalid arguments for {name} at {location}: {exception.message}") from exception


def to_json_safe(value: Any) -> Any:
    """规范化时间线中的 NumPy、路径等非 JSON 数据。"""
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return to_json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: to_json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    return value


def parse_task(task_spec: TaskSpec, text: str) -> TaskRequest | None:
    tokens = text.split()
    command = task_spec["command"]
    if tokens[0].startswith("/harnessvla-") and tokens[0] != command:
        raise ValueError(f"unknown Dashboard command: {tokens[0]}")
    if tokens[0] != command:
        return None

    fields = task_spec["fields"]
    if len(tokens) != len(fields) + 1:
        raise ValueError(f"expected {task_spec['usage']}")

    request: TaskRequest = {}
    for field, raw in zip(fields, tokens[1:], strict=True):
        name = field["name"]
        choices = field.get("choices", ())
        if choices and raw not in choices:
            raise ValueError(f"unsupported {name}: {raw}")
        if field.get("kind") != "integer":
            request[name] = raw
            continue
        if INTEGER.fullmatch(raw) is None:
            raise ValueError(f"{name} must be an integer, got {raw!r}")
        value = int(raw)
        minimum = field.get("minimum")
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {value}")
        request[name] = value
    return request


def format_task(task_spec: TaskSpec, key: Literal["display", "output_slug"], request: TaskRequest) -> str:
    return task_spec[key].format(**request)


@dataclass(frozen=True, slots=True)
class ClaimedTask:
    """保存会话控制器领取的最新任务命令。"""

    number: int
    request: TaskRequest
    output_dir: Path


class DashboardState:
    """维护顺序执行 Dashboard 会话的线程安全视图。"""

    @property
    def enabled(self) -> bool:
        return True

    def __init__(self, *, output_dir: str | Path, dashboard_spec: DashboardSpec) -> None:
        root = Path(output_dir)
        self.dashboard_spec = dashboard_spec
        self.video_path = root / "episode.mp4"
        self._session_root = root
        self._task_spec = dashboard_spec["task"]
        self._runtime_components = dashboard_spec["runtime_components"]
        self._runtime_names = {component["name"] for component in self._runtime_components}
        self._primitive_allowlist = dashboard_spec["primitives"]

        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._next_model: str | None = None
        self._task_state: str | None = None
        self._terminated = False
        self._truncated = False
        self._error: str | None = None
        self._usage = {"in": 0, "out": 0, "tool_calls": 0}
        self._planner_usage_base = {"in": 0, "out": 0, "tool_calls": 0}
        self._runtime = {component["name"]: {"status": "pending", "error": None} for component in self._runtime_components}
        self._events: list[dict[str, Any]] = []
        self._timeline: list[dict[str, Any]] = []
        self._frames: dict[str, bytes] = {}
        self._frame_idx = -1
        self.env_state: EnvState | None = None
        self._state_step_offset = 0
        self._action_video_paths: dict[int, Path] = {}
        self._accepting_input = False
        self._planner_activity: PlannerActivity = "starting"
        self._interrupt_requested = False
        self._interrupt_in_flight = False
        self._messages: list[DashboardMessage] = []
        self._messages_by_id: dict[str, DashboardMessage] = {}
        self._next_pending_message_index = 0
        self._last_interaction_error: str | None = None
        self._interaction_version = 0
        self._projection_version = 0
        self._session_state = "starting_shared_services"
        self._task_generation = 0
        self._pending_task: TaskRequest | None = None
        self._current_task: TaskRequest | None = None
        self._control_feedback: list[str] = []
        self._control_error: str | None = None
        self._shutdown_requested = False
        self._toolkit: Toolkit | None = None
        self._active_primitive_calls: dict[int, int] = {}
        self._manual_results: list[str] = []
        self._explore_paused = False
        self._exploration_message: DashboardMessage | None = None
        self.operator: HumanInTheLoopInput | None = None
        self.operator_verdict: str | None = None
        self.operator_exploration = False

    def operator_changed(self) -> None:
        with self._condition:
            self._projection_changed_locked()

    def operator_snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {
                "active": self._toolkit is not None,
                "pending": self.operator.snapshot() if self.operator else None,
                "exploration": self.operator_exploration,
            }

    def _finish_operator_locked(self, verdict: str) -> None:
        if self._toolkit is None:
            raise ValueError("no matching active operator task")
        if not self._toolkit.request_direct_verdict(verdict):
            raise ValueError("operator verdict refused in current state")
        self.operator_verdict = verdict
        self._pending_task = None
        self._session_state = "switch_pending"
        self._accepting_input = False
        self.operator.close()
        self._interaction_changed_locked()

    def bind_toolkit(self, toolkit: Toolkit) -> None:
        """通过 Dashboard 接口公开当前任务工具集。"""
        with self._condition:
            if self._toolkit is not None and self._toolkit is not toolkit:
                raise RuntimeError("a Dashboard Toolkit is already bound")
            self._toolkit = toolkit
            self._projection_changed_locked()

    def unbind_toolkit(self, toolkit: Toolkit) -> None:
        """停止接收调用，取消并等待工具集执行结束。"""
        toolkit_key = id(toolkit)
        with self._condition:
            if self._toolkit is toolkit:
                self._toolkit = None
                if self.operator is not None:
                    self.operator.close()
                    self.operator = None
                self._projection_changed_locked()
        toolkit.cancel_active_and_wait()
        with self._condition:
            self._condition.wait_for(lambda: self._active_primitive_calls.get(toolkit_key, 0) == 0)

    def _primitives_available_locked(self) -> bool:
        """判断当前规划边界是否允许手动动作。"""
        return (
            self._toolkit is not None
            and self._session_state != "switch_pending"
            and self._planner_activity == "idle"
            and not self._active_primitive_calls
            and not any(message.status == "sending" for message in self._messages)
        )

    def primitive_specs(self) -> list[dict[str, Any]]:
        """按机器人允许列表返回控制参数结构。"""
        with self._lock:
            toolkit = self._toolkit
            allowlist = self._primitive_allowlist
            if not self._primitives_available_locked():
                raise InteractionUnavailableError("TaskRun primitives are not available")
            assert toolkit is not None
            by_name = {
                spec.get("name"): spec
                for spec in [{"name": declaration.name, "input_schema": substitute(declaration.input_schema)} for declaration in toolkit.list_tools()]
            }
            primitives = []
            for name in allowlist:
                spec = by_name.get(name)
                if spec is None:
                    continue
                schema = spec.get("input_schema")
                try:
                    primitive_validator(name, schema)
                except PrimitiveConfigError as exception:
                    logger.warning("omitting Dashboard primitive: %s", exception)
                    continue
                primitives.append({"name": name, "input_schema": schema})
            return primitives

    def execute_primitive(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """通过当前工具集执行允许的动作。"""
        with self._condition:
            toolkit = self._toolkit
            if not self._primitives_available_locked():
                raise InteractionUnavailableError("TaskRun primitives are not available")
            assert toolkit is not None
            if name not in self._primitive_allowlist:
                raise ValueError(f"primitive is not allowed: {name}")
            available = {
                spec.get("name"): spec
                for spec in [{"name": declaration.name, "input_schema": substitute(declaration.input_schema)} for declaration in toolkit.list_tools()]
            }
            spec = available.get(name)
            if spec is None:
                raise ValueError(f"primitive is not available: {name}")
            validate_primitive_arguments(name, arguments, spec.get("input_schema"))
            self._pause_exploration_locked()
            toolkit_key = id(toolkit)
            self._active_primitive_calls[toolkit_key] = self._active_primitive_calls.get(toolkit_key, 0) + 1
        summary = {"tool": name, "arguments": arguments, "outcome": "execution outcome unknown"}
        try:
            result = toolkit.execute_tool(name, arguments)
            result_fields = result.to_dict()
            log = result_fields.get("log")
            if isinstance(log, dict) and isinstance(log.get("result"), dict):
                # Stateful tools wrap the primitive result in the observation log.
                result_fields = {**log["result"], **result_fields}
            summary["result"] = {
                k: result_fields[k]
                for k in (
                    "success",
                    "completed",
                    "executed_steps",
                    "executed_actions",
                    "stop_reason",
                    "recoverable",
                    "error",
                    "state_capture_error",
                    "episode_status",
                )
                if k in result_fields
            }
            summary["outcome"] = "returned; consult actual result, not transport success"
            return result
        except Exception as exception:
            summary["error"] = f"{type(exception).__name__}: {exception}"
            raise
        finally:
            with self._condition:
                if self._toolkit is toolkit:
                    self._manual_results.append(json.dumps(summary, default=str)[:6000])
                remaining = self._active_primitive_calls[toolkit_key] - 1
                if remaining:
                    self._active_primitive_calls[toolkit_key] = remaining
                else:
                    del self._active_primitive_calls[toolkit_key]
                self._interaction_changed_locked()

    @property
    def session_state(self) -> str:
        with self._lock:
            return self._session_state

    @property
    def task_replacement_requested(self) -> bool:
        with self._lock:
            return self._session_state == "switch_pending"

    @property
    def task_finalization_cancelled(self) -> bool:
        """判断替换、终止或会话关闭是否禁止发布。"""
        with self._lock:
            return self._pending_task is not None or self._shutdown_requested or self._session_state == "fatal" or self.operator_verdict == "abort"

    def shared_services_ready(self) -> None:
        """共享服务启动后开放任务命令入口。"""
        with self._condition:
            if self._session_state == "fatal":
                return
            self._session_state = "ready"
            self._planner_activity = "ended"
            self._accepting_input = False
            self._control_error = None
            self._interaction_changed_locked()

    def fail_session(self, error: BaseException | str) -> None:
        """共享服务失败时终止当前内存会话。"""
        with self._condition:
            self._session_state = "fatal"
            self._error = str(error)
            self._control_error = str(error)
            self._pending_task = None
            self._seal_interaction_locked()
            self._interaction_changed_locked()

    def request_shutdown(self) -> None:
        """唤醒控制器，继续执行进程级清理。"""
        with self._condition:
            self._shutdown_requested = True
            self._interaction_changed_locked()

    def continue_exploration(self, *, explicit: bool = False) -> None:
        with self._condition:
            if self._explore_paused and not explicit:
                return
            if not self._primitives_available_locked():
                if explicit:
                    raise InteractionUnavailableError("Wait for the active Agent/tool to finish or interrupt it first")
                return
            toolkit = self._toolkit
            key = id(toolkit)
            self._active_primitive_calls[key] = 1
        try:
            message = toolkit.exploration_continuation(explicit=True) if explicit else toolkit.exploration_continuation()
            with self._condition:
                if (
                    self._toolkit is not toolkit
                    or self._session_state == "switch_pending"
                    or self._interrupt_requested
                    or self._interrupt_in_flight
                    or (self._explore_paused and not explicit)
                ):
                    return
                if message:
                    if not self._accepting_input or self._planner_activity != "idle":
                        return
                    self._explore_paused = False
                    queued = DashboardMessage(message_id=f"msg_{uuid.uuid4().hex}", text=message, status="pending")
                    self._exploration_message = queued
                    self._messages.append(queued)
                    self._messages_by_id[queued.message_id] = queued
                elif explicit:
                    raise ValueError("Continuation refused: inspect status; operator recovery or new evidence is required")
        except Exception as exception:
            if explicit:
                raise
            with self._condition:
                self._control_error = f"Explore continuation unavailable: {exception}"
        finally:
            with self._condition:
                self._active_primitive_calls.pop(key, None)
                self._interaction_changed_locked()

    def submit_input(self, text: str, *, operator_context=None) -> DashboardMessage | TaskRequest | None:
        """分派本地任务命令或普通会话消息。"""
        if not isinstance(text, str) or not text.strip():
            return self._submit_message(text)
        command = text.strip().lower()
        if command in self.dashboard_spec.get("operator_commands", {}):
            guidance = self.dashboard_spec["operator_commands"][command]
            if guidance is not None:
                raise ValueError(guidance)
            self.continue_exploration(explicit=True)
            return {"command": command}
        with self._condition:
            if self.operator is not None and command in {"/done", "/continue", "/success", "/failure", "/abort"}:
                if not isinstance(operator_context, dict):
                    raise ValueError("operator_context must be an object")
                if operator_context.get("generation") != self._task_generation or self._session_state == "switch_pending" or self._toolkit is None:
                    raise ValueError("expired operator task")
                pending = self.operator.snapshot()
                request_id = pending["id"] if pending else None
                if operator_context.get("request_id") != request_id:
                    raise ValueError("expired operator request")
                if not self.operator_exploration:
                    if not pending or not (
                        pending["kind"] == "reset"
                        and command in {"/done", "/abort"}
                        or pending["kind"] == "verdict"
                        and command in {"/success", "/failure", "/continue"}
                    ):
                        raise ValueError("evaluation accepts only a matching pending reset or verdict reply")
                    self.operator.reply(request_id, command[1:])
                elif command in {"/success", "/failure", "/abort"}:
                    if pending and pending["kind"] == "reset" and command != "/abort":
                        raise ValueError("scene reset is not confirmed")
                    self._finish_operator_locked(command[1:])
                else:
                    self.operator.reply(request_id, command[1:])
                self._control_feedback = [f"{command} accepted"]
                self._interaction_changed_locked()
                return None
        try:
            request = parse_task(self._task_spec, text)
        except ValueError as exception:
            with self._condition:
                self._control_error = str(exception)
                self._interaction_changed_locked()
            raise
        if request is not None:
            self.request_task(request)
            return request
        return self._submit_message(text)

    def request_task(self, request: TaskRequest) -> None:
        """原子保存最新任务请求并关闭旧输入。"""
        with self._condition:
            if self._session_state == "fatal":
                raise InteractionUnavailableError("Dashboard Session is fatal")
            if self._session_state == "starting_shared_services":
                raise InteractionUnavailableError("Dashboard Session is still starting shared services")

            self._pending_task = dict(request)
            self._control_error = None
            self._control_feedback = []

            active = self._task_state in {"starting", "running"}
            if active:
                self._session_state = "switch_pending"
                self._accepting_input = False
                for message in self._messages:
                    if message.status == "pending":
                        message.status = "unsent"
                        message.error = None
            else:
                self._session_state = "task_starting"
            self._interaction_changed_locked()

    def set_next_model(self, model: str) -> None:
        """为后续任务切换模型，不修改当前任务。"""
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        with self._condition:
            self._next_model = model.strip()

    def wait_for_task(self, timeout: float | None = None) -> ClaimedTask | None:
        """等待并领取最新待执行任务。"""
        with self._condition:
            self._condition.wait_for(lambda: self._pending_task is not None or self._shutdown_requested or self._session_state == "fatal", timeout=timeout)
            if self._shutdown_requested or self._session_state == "fatal":
                return None
            if self._pending_task is None:
                return None

            request = self._pending_task
            if self._next_model is not None:
                request = {**request, "model": self._next_model}
            self._pending_task = None
            self._task_generation += 1
            number = self._task_generation
            output_dir = self._session_root / "tasks" / f"{number:04d}_{self._task_output_slug(request)}"
            self._begin_task_locked(request, output_dir=output_dir)
            return ClaimedTask(number=number, request=request, output_dir=output_dir)

    def complete_task_replacement(self, error: str | None = None) -> None:
        """在当前调度边界结束旧规划器。"""
        with self._condition:
            if self._session_state != "switch_pending":
                return
            if error is not None:
                self._last_interaction_error = str(error)
            self._seal_interaction_locked()
            self._interaction_changed_locked()

    def report_task_warning(self, warning: str) -> None:
        """显示任务警告，不改变成功状态。"""
        with self._condition:
            self._control_feedback.append(str(warning))
            self._interaction_changed_locked()

    def complete_task(self, *, state: Literal["succeeded", "failed", "cancelled"], error: BaseException | str | None = None) -> None:
        """结束当前任务并重新开放任务命令入口。"""
        if state not in terminal_run_states:
            raise ValueError(f"invalid terminal run state: {state!r}")
        with self._condition:
            if self.operator_verdict is not None and error is None:
                state = {"success": "succeeded", "failure": "failed", "abort": "cancelled"}[self.operator_verdict]
            self._task_state = state
            self._error = None if error is None else str(error)
            self._seal_interaction_locked()
            self._reset_unique_components_locked()
            self._session_state = "task_starting" if self._pending_task is not None else "ready"
            if error is not None:
                self._control_error = str(error)
            self._interaction_changed_locked()

    def _begin_task_locked(self, request: TaskRequest, *, output_dir: Path) -> None:
        self._current_task = request
        self.operator = None
        self.operator_verdict = None
        self.operator_exploration = False
        self.video_path = output_dir / "episode.mp4"
        self._session_state = "task_starting"
        self._task_state = "starting"
        self._terminated = False
        self._truncated = False
        self._error = None
        self._usage = {"in": 0, "out": 0, "tool_calls": 0}
        self._planner_usage_base = {"in": 0, "out": 0, "tool_calls": 0}
        self._reset_unique_components_locked()
        self._events = []
        self._timeline = []
        self._frames = {}
        self._frame_idx = -1
        self.env_state = None
        self._state_step_offset = 0
        self._action_video_paths = {}
        self._accepting_input = False
        self._planner_activity = "starting"
        self._interrupt_requested = False
        self._interrupt_in_flight = False
        self._messages = []
        self._messages_by_id = {}
        self._next_pending_message_index = 0
        self._manual_results = []
        self._explore_paused = False
        self._exploration_message = None
        self._last_interaction_error = None
        self._control_error = None
        self._control_feedback = []
        self._interaction_changed_locked()

    def _task_output_slug(self, request: TaskRequest) -> str:
        raw = format_task(self._task_spec, "output_slug", request)
        slug = unsafe_slug.sub("_", raw).strip("._")
        if not slug:
            raise ValueError("Dashboard task output slug must not be empty")
        return slug

    @property
    def planner_activity(self) -> PlannerActivity:
        """返回当前规划器的输入活动状态。"""
        with self._lock:
            return self._planner_activity

    @property
    def interaction_version(self) -> int:
        """返回供交互桥接等待的单调状态版本。"""
        with self._lock:
            return self._interaction_version

    def set_planner_activity(self, activity: PlannerActivity, *, accepting_input: bool | None = None) -> None:
        """更新规划器活动状态，已结束会话不可重新开放。"""
        if activity not in planner_activities:
            raise ValueError(f"unknown planner activity: {activity!r}")
        with self._condition:
            if self._planner_activity == "ended" and activity != "ended":
                raise InteractionUnavailableError("Dashboard Session has ended")
            if activity == "ended":
                self._seal_interaction_locked()
                self._interaction_changed_locked()
                return
            changed = self._planner_activity != activity
            self._planner_activity = activity
            if accepting_input is not None:
                requested_accepting = bool(accepting_input)
                if self._task_state in terminal_run_states:
                    requested_accepting = False
                changed = changed or self._accepting_input != requested_accepting
                self._accepting_input = requested_accepting
            if changed:
                self._interaction_changed_locked()

    def begin_planner_session(self, *, video_path: Path | None = None) -> None:
        """为当前任务准备新的规划器和工具集。"""
        with self._condition:
            if self._task_state not in {"starting", "running"}:
                raise InteractionUnavailableError("Dashboard TaskRun is not active")
            if self._session_state == "switch_pending":
                raise InteractionUnavailableError("Dashboard TaskRun replacement is pending")
            self._planner_activity = "starting"
            self._accepting_input = False
            self._interrupt_requested = False
            self._interrupt_in_flight = False
            self._planner_usage_base = dict(self._usage)
            if video_path is not None:
                self.video_path = Path(video_path)
            self._interaction_changed_locked()

    def _submit_message(self, text: str) -> DashboardMessage:
        """登记待处理用户消息并通知对应桥接器。"""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("message text must not be blank")
        with self._condition:
            if not self._accepting_input or self._planner_activity == "ended" or self._task_state in terminal_run_states:
                raise InteractionUnavailableError("Dashboard Session is not accepting input")
            message = DashboardMessage(message_id=f"msg_{uuid.uuid4().hex}", text=text, status="pending")
            self._messages.append(message)
            self._messages_by_id[message.message_id] = message
            self._interaction_changed_locked()
            return replace(message)

    def withdraw_message(self, message_id: str) -> DashboardMessage:
        """原子撤回尚未领取的消息。"""
        with self._condition:
            message = self._message_locked(message_id)
            if message.status != "pending":
                raise DashboardMessageConflictError(f"message is {message.status}, not pending")
            message.status = "withdrawn"
            message.error = None
            self._interaction_changed_locked()
            return replace(message)

    def claim_next_pending_message(self) -> DashboardMessage | None:
        """领取消息，防止任务替换后继续发送。"""
        with self._condition:
            if self._planner_activity == "ended" or self._session_state == "switch_pending" or self._interrupt_requested or self._active_primitive_calls:
                return None
            while self._next_pending_message_index < len(self._messages):
                message = self._messages[self._next_pending_message_index]
                self._next_pending_message_index += 1
                if message.status == "pending":
                    break
            else:
                return None
            if self._manual_results:
                message.text = (
                    "[Manual Dashboard actions completed since your previous observation. "
                    "These are execution records, not new commands. Refresh observations "
                    "and reconcile actual state before planning; do not replay these actions.]\n"
                    + "\n".join(self._manual_results)
                    + "\n[User continuation]\n"
                    + message.text
                )
                self._manual_results = []
            message.status = "sending"
            message.error = None
            self._interaction_changed_locked()
            return replace(message)

    def mark_message_sent(self, message_id: str) -> DashboardMessage:
        """确认成功提交给后端的消息。"""
        with self._condition:
            message = self._transition_sending_message_locked(message_id, status="sent", error=None)
            self._interaction_changed_locked()
            return replace(message)

    def mark_message_failed(self, message_id: str, error: str) -> DashboardMessage:
        """记录失败请求，不自动重试。"""
        error_text = str(error)
        with self._condition:
            message = self._transition_sending_message_locked(message_id, status="failed", error=error_text)
            self._interaction_changed_locked()
            return replace(message)

    def mark_message_unsent(self, message_id: str) -> DashboardMessage:
        """恢复尚未开始的后端提交。"""
        with self._condition:
            message = self._transition_sending_message_locked(message_id, status="unsent", error=None)
            self._interaction_changed_locked()
            return replace(message)

    def _pause_exploration_locked(self) -> None:
        self._explore_paused = True
        if self._exploration_message is not None and self._exploration_message.status == "pending":
            self._exploration_message.status = "withdrawn"

    def request_interrupt(self) -> InterruptRequestResult:
        """登记 Esc 中断请求，不等待规划后端。"""
        with self._condition:
            self._pause_exploration_locked()
            if self._interrupt_requested:
                return "duplicate"
            if self._planner_activity != "busy" or self._task_state in terminal_run_states:
                return "noop"
            self._interrupt_requested = True
            self._interrupt_in_flight = False
            self._interaction_changed_locked()
            return "accepted"

    def claim_interrupt_request(self) -> bool:
        """领取排队中断并保持其可见请求状态。"""
        with self._condition:
            if not self._interrupt_requested or self._interrupt_in_flight:
                return False
            self._interrupt_in_flight = True
            self._interaction_changed_locked()
            return True

    def complete_interrupt(self, error: str | None = None) -> None:
        """记录 SDK 中断完成或错误结果。"""
        with self._condition:
            if not self._interrupt_requested or not self._interrupt_in_flight:
                raise DashboardInteractionError("no interrupt request is in flight")
            self._interrupt_requested = False
            self._interrupt_in_flight = False
            if error is not None:
                self._last_interaction_error = str(error)
            else:
                self._last_interaction_error = None
            self._interaction_changed_locked()

    def seal_interaction(self) -> None:
        """结束输入，将全部未完成消息保留为未发送。"""
        with self._condition:
            self._seal_interaction_locked()
            self._interaction_changed_locked()

    def wait_for_interaction_change(self, since: int, timeout: float | None = None) -> int:
        """等待交互状态变化并返回最新版本。"""
        with self._condition:
            self._condition.wait_for(lambda: self._interaction_version != since, timeout=timeout)
            return self._interaction_version

    def emit(self, event: DashboardEvent) -> None:
        """将结构化事件更新到前端状态。"""
        if isinstance(event, TranscriptEvent):
            with self._condition:
                self._events.append(event.payload)
                self._projection_changed_locked()
            return
        if isinstance(event, UsageEvent):
            with self._condition:
                self._usage = {
                    "in": self._planner_usage_base["in"] + int(event.inp),
                    "out": self._planner_usage_base["out"] + int(event.out),
                    "tool_calls": (self._planner_usage_base["tool_calls"] + int(event.tool_calls)),
                }
                self._projection_changed_locked()
            return
        if isinstance(event, RuntimeStatusEvent):
            self._apply_runtime_status(event)
            return
        if isinstance(event, StepRecordEvent):
            with self._lock:
                if event.env_state is not self.env_state:
                    self._state_step_offset = max(0, self._frame_idx + 1)
                    self.env_state = event.env_state
                step_offset = self._state_step_offset
            self.on_step(event.record, step_offset=step_offset)
            return
        if isinstance(event, RunStartedEvent):
            self._start()
            return
        raise TypeError(f"unsupported dashboard event: {type(event).__name__}")

    def _apply_runtime_status(self, event: RuntimeStatusEvent) -> None:
        if event.component not in self._runtime_names:
            raise ValueError(f"unknown runtime component: {event.component!r}")
        if event.status not in runtime_statuses:
            raise ValueError(f"unknown runtime status: {event.status!r}")
        with self._condition:
            self._runtime[event.component] = {"status": event.status, "error": None if event.error is None else str(event.error)}
            self._projection_changed_locked()

    def _runtime_snapshot(self) -> dict[str, dict[str, str | None]]:
        """在持锁状态下复制运行服务状态。"""
        return {component: dict(status) for component, status in self._runtime.items()}

    def _reset_unique_components_locked(self) -> None:
        for component in self._runtime_components:
            if component["scope"] != "unique":
                continue
            self._runtime[component["name"]] = {"status": "pending", "error": None}

    def on_step(self, record: StepRecord, *, step_offset: int = 0) -> None:
        """将机器人步骤投影为图像和时间线事件。"""
        display_step = step_offset + record.step_idx
        self._update_step_frames(record, display_step=display_step)
        command = record.command
        if not isinstance(command, dict) or not command.get("action"):
            return
        action_video = min((name for name in record.artifacts if name.endswith(".mp4")), default=None)
        item = {
            "step": display_step,
            "action": str(command.get("action")),
            "args": {key: value for key, value in command.items() if key != "action"},
            "result": to_json_safe(record.result),
            "elapsed_s": record.elapsed_s,
            "terminated": record.terminated,
            "truncated": record.truncated,
            "has_action_video": action_video is not None,
        }
        with self._condition:
            self._timeline.append(item)
            if action_video is not None and self.env_state is not None:
                self._action_video_paths[display_step] = self.env_state.artifact_path(action_video, step=record.step_idx)
            self._terminated = self._terminated or record.terminated
            self._truncated = self._truncated or record.truncated
            self._projection_changed_locked()

    def _update_step_frames(self, record: StepRecord, *, display_step: int) -> None:
        """从步骤产物中读取 Dashboard 图像字节。"""
        env_state = self.env_state
        if env_state is None:
            return
        frames: dict[str, bytes] = {}
        for artifact in sorted(record.artifacts):
            name = Path(artifact)
            if name.suffix.lower() != ".png":
                continue
            try:
                frames[name.stem] = env_state.load_bytes(artifact, step=record.step_idx)
            except FileNotFoundError:
                continue
        self._update_frames(step=display_step, frames=frames)

    def _update_frames(self, *, step: Any, frames: dict[str, bytes]) -> None:
        try:
            frame_idx = int(step)
        except (TypeError, ValueError):
            frame_idx = None
        with self._condition:
            if frame_idx is not None and frame_idx < self._frame_idx:
                return
            self._frames = dict(frames)
            if frame_idx is not None:
                self._frame_idx = frame_idx
            self._projection_changed_locked()

    def _start(self) -> None:
        with self._condition:
            self._task_state = "running"
            if self._session_state != "switch_pending":
                self._session_state = "running"
            self._interaction_changed_locked()

    def _transition_sending_message_locked(self, message_id: str, *, status: Literal["sent", "failed", "unsent"], error: str | None) -> DashboardMessage:
        message = self._message_locked(message_id)
        if message.status != "sending":
            raise DashboardMessageConflictError(f"message is {message.status}, not sending")
        message.status = status
        message.error = error
        return message

    def _message_locked(self, message_id: str) -> DashboardMessage:
        try:
            return self._messages_by_id[message_id]
        except KeyError as exception:
            raise UnknownDashboardMessageError(f"unknown Dashboard message: {message_id}") from exception

    def _seal_interaction_locked(self) -> None:
        self._planner_activity = "ended"
        self._accepting_input = False
        self._interrupt_requested = False
        self._interrupt_in_flight = False
        for message in self._messages:
            if message.status not in {"pending", "sending"}:
                continue
            message.status = "unsent"
            message.error = None

    def _interaction_changed_locked(self) -> None:
        self._interaction_version += 1
        self._projection_changed_locked()

    def _projection_changed_locked(self) -> None:
        self._projection_version += 1
        self._condition.notify_all()

    def _interaction_snapshot_locked(self) -> dict[str, Any]:
        return {
            "input_mode": self._input_mode_locked(),
            "planner_activity": self._planner_activity,
            "interrupt_requested": self._interrupt_requested,
            "messages": [message.as_dict() for message in self._messages],
            "last_error": self._last_interaction_error,
        }

    def _input_mode_locked(self) -> InputMode:
        if self._session_state in {"starting_shared_services", "fatal"}:
            return "disabled"
        if self._session_state == "running" and self._accepting_input:
            return "conversation"
        return "command_only"

    def _command_snapshot(self, request: TaskRequest | None) -> dict[str, Any] | None:
        if request is None:
            return None
        return {"label": format_task(self._task_spec, "display", request)}

    def _session_fields_locked(self) -> dict[str, Any]:
        return {
            "session_state": self._session_state,
            "task_generation": self._task_generation,
            "current_task": self._command_snapshot(self._current_task),
            "pending_task": self._command_snapshot(self._pending_task),
            "control_feedback": list(self._control_feedback),
            "control_error": self._control_error,
            "operator": self.operator_snapshot(),
        }

    def _visible_state_locked(self) -> str:
        if self._session_state == "fatal":
            return "failed"
        if self._session_state in {"starting_shared_services", "task_starting"}:
            return "starting"
        return self._task_state or self._session_state

    def events_since(self, since: int) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events[since:])

    def frame(self, kind: str) -> bytes | None:
        with self._lock:
            return self._frames.get(kind)

    def action_video_path(self, step: int) -> Path | None:
        with self._lock:
            path = self._action_video_paths.get(int(step))
        return path if path is not None and path.exists() else None

    def has_video(self) -> bool:
        with self._lock:
            return self._task_state in terminal_run_states and self.video_path.exists()

    def _frame_snapshot(self) -> tuple[int, dict[str, bool]]:
        return self._frame_idx, dict.fromkeys(self._frames, True)

    def _snapshot_locked(self) -> dict[str, Any]:
        frame_idx, frame_available = self._frame_snapshot()
        return {
            "state": self._visible_state_locked(),
            "terminated": self._terminated,
            "truncated": self._truncated,
            "error": self._error,
            "usage": dict(self._usage),
            "runtime": self._runtime_snapshot(),
            "has_video": (self._task_state in terminal_run_states and self.video_path.exists()),
            "frame_idx": frame_idx,
            "frame_available": frame_available,
            "n_events": len(self._events),
            "n_steps": len(self._timeline),
            "primitives_available": self._primitives_available_locked(),
            "interaction": self._interaction_snapshot_locked(),
            **self._session_fields_locked(),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def wait_for_snapshot(self, since: int, timeout: float | None = None) -> tuple[int, dict[str, Any] | None]:
        """等待可见状态变化并返回最新快照。"""
        with self._condition:
            self._condition.wait_for(lambda: self._projection_version != since, timeout=timeout)
            version = self._projection_version
            if version == since:
                return version, None
            return version, self._snapshot_locked()

    def session_detail(self, *, timeline_since: int = 0) -> dict[str, Any]:
        """返回快照及指定位置之后的时间线增量。"""
        with self._lock:
            since = int(timeline_since)
            if since < 0 or since > len(self._timeline):
                since = 0
            return {**self._snapshot_locked(), "timeline": list(self._timeline[since:])}
