# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""在工具执行和环境动作边界捕获真实动作、预测与反馈。"""

from __future__ import annotations
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Literal
import numpy as np
from harnessvla.session import EnvState, MissingInfo, Payload


class ToolCallCapture:
    """将执行状态更新绑定到已登记工具调用。"""

    def __init__(self, state: EnvState, tool_call_id: str) -> None:
        self.state = state
        self.tool_call_id = tool_call_id
        self.started = False
        self.finished = False
        self._result_captured = False
        self.action_source: Literal["tool_computed", "direct"] = "tool_computed"
        self.prediction_id: str | None = None

    @contextmanager
    def bind(self) -> Iterator[None]:
        """将工具调用上下文传递给异步任务和工作线程。"""
        token = current_tool_call.set(self)
        try:
            yield
        finally:
            current_tool_call.reset(token)

    def start(self, *, action_source: Literal["tool_computed", "direct"] = "tool_computed") -> None:
        """记录工具实际开始执行的时刻。"""
        self.state.update_tool_call(self.tool_call_id, status="running", started_at=datetime.now(timezone.utc))
        self.action_source = action_source
        self.started = True

    def result(self, payload: Payload) -> None:
        """在适配器转换前保存原始执行结果。"""
        self.state.update_tool_call(self.tool_call_id, raw_result=payload, missing={"raw_result": None})
        self._result_captured = True

    def finish(self, status: Literal["completed", "failed", "cancelled"], detail: str = "") -> None:
        """结束执行记录，不为未启动调用编造时间戳。"""
        missing = {}
        if not self._result_captured:
            missing["raw_result"] = MissingInfo("not_recorded" if self.started else "not_applicable", detail)
        self.state.update_tool_call(
            self.tool_call_id, status=status if self.started else "not_executed", ended_at=datetime.now(timezone.utc) if self.started else None, missing=missing
        )
        self.finished = True


current_tool_call: ContextVar[ToolCallCapture | None] = ContextVar("harnessvla_tool_call", default=None)


class CapturingEnvClient:
    """记录当前 API 工具调用实际执行的环境动作。"""

    def __init__(self, wrapped: Any, state: EnvState, *, capture_call: Callable[..., dict[str, Any]] | None = None) -> None:
        self.wrapped = wrapped
        self.state = state
        self._capture_call = capture_call
        self._observation_id: str | None = None
        self._last_execution_failed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped, name)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        """重置客户端并清除旧观测关联。"""
        self._observation_id = None
        self._last_execution_failed = True
        result = self.wrapped.reset(*args, **kwargs)
        self._last_execution_failed = False
        return result

    def step(self, *args: Any, **kwargs: Any) -> Any:
        """执行并记录单步动作，返回客户端原始结果。"""
        return self._execute("step", *args, **kwargs)

    def chunk_step(self, *args: Any, **kwargs: Any) -> Any:
        """执行并记录动作批次，返回客户端原始结果。"""
        return self._execute("chunk_step", *args, **kwargs)

    @contextmanager
    def prediction(self, instruction: str) -> Iterator[str | None]:
        """将已执行动作归入一次 VLA 预测。"""
        capture = current_tool_call.get()
        if capture is None or capture.state is not self.state:
            yield None
            return
        prediction_id = self.state.register_prediction(tool_call_id=capture.tool_call_id, instruction=instruction)
        previous = capture.prediction_id
        capture.prediction_id = prediction_id
        try:
            yield prediction_id
        finally:
            capture.prediction_id = previous

    def _execute(self, method: str, *args: Any, **kwargs: Any) -> Any:
        operation = getattr(self.wrapped, method)
        capture = current_tool_call.get()
        if capture is None or capture.state is not self.state:
            self._observation_id = None
            self._last_execution_failed = True
            result = operation(*args, **kwargs)
            self._last_execution_failed = False
            return result
        try:
            response = self._capture_call(method, *args, **kwargs) if self._capture_call is not None else operation(*args, capture=True, **kwargs)
        except BaseException as exception:
            self._observation_id = None
            self._last_execution_failed = True
            self.state.update_tool_call(
                capture.tool_call_id,
                missing={
                    "after_observation_id": MissingInfo("capture_failed", f"Environment execution is unconfirmed: {type(exception).__name__}: {exception}")
                },
            )
            raise
        previous_failed = self._last_execution_failed
        self._last_execution_failed = False
        if not response["steps"]:
            return response["result"]

        previous_observation_id = self._observation_id
        if previous_observation_id is None:
            before = response["before_observation"]
            if previous_failed and response.get("before_observation_cached", False):
                payload = Payload(
                    format=before["format"],
                    data=None,
                    completeness="partial",
                    missing={"": MissingInfo("capture_failed", "Cached observation may be stale after failed environment execution.")},
                )
            else:
                payload = self._payload(before)
            previous_observation_id = self.state.register_observation(payload=payload)
        first_before_id = previous_observation_id
        for step in response["steps"]:
            next_observation_id = self.state.register_observation(payload=self._payload(step["after_observation"]))
            self.state.register_action(
                tool_call_id=capture.tool_call_id,
                source="vla" if capture.prediction_id is not None else capture.action_source,
                prediction_id=capture.prediction_id,
                action=self._payload(step["action"]),
                before_observation_id=previous_observation_id,
                after_observation_id=next_observation_id,
                result=self._payload(step["result"]),
            )
            previous_observation_id = next_observation_id
        self._observation_id = previous_observation_id
        tool_call = self.state.get_tool_call(capture.tool_call_id)
        self.state.update_tool_call(
            capture.tool_call_id,
            before_observation_id=tool_call.before_observation_id or first_before_id,
            after_observation_id=previous_observation_id,
            missing={"before_observation_id": None, "after_observation_id": None},
        )
        # A policy can fail to consume feedback after the environment confirmed a step.
        if (error := response.get("post_execution_error")) is not None:
            raise error
        return response["result"]

    def _payload(self, data: dict[str, Any]) -> Payload:
        """解码数据，将非内联数组和字节保存为附件。"""
        payload = Payload(**data)
        payload.missing = {path: MissingInfo(**reason) for path, reason in payload.missing.items()}

        def store(value: Any, pointer: str = "") -> Any:
            if isinstance(value, np.ndarray) and pointer in payload.inline_array_paths:
                return value
            if isinstance(value, (np.ndarray, bytes)):
                try:
                    return self.state.save_trajectory_artifact(value)
                except OSError as exception:
                    payload.completeness = "partial"
                    payload.missing[pointer] = MissingInfo("capture_failed", f"{type(exception).__name__}: {exception}")
                    return None
            if isinstance(value, dict):
                return {key: store(item, f"{pointer}/{key.replace('~', '~0').replace('/', '~1')}") for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [store(item, f"{pointer}/{index}") for index, item in enumerate(value)]
            return value

        payload.data = store(payload.data)
        return payload
