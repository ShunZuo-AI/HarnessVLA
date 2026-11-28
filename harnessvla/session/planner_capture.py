# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""记录任务配置、模型调用、输入输出和工具反馈。"""

from __future__ import annotations
import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from typing import TYPE_CHECKING, Any
from pydantic import TypeAdapter
from pydantic_ai import ModelRetry, RunContext, ToolCallPart
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_core import to_jsonable_python
from harnessvla.session import EnvState, MissingInfo, Payload
from harnessvla.session.env_capture import ToolCallCapture
from harnessvla.utils.mcp_servers import public_spec
from harnessvla.utils.run_logging import get_logger

if TYPE_CHECKING:
    from harnessvla.environment_runtime.robot_spec import RunConfig
    from harnessvla.planner.planner_interface import PlannerResult

logger = get_logger("task_capture")

SDK_VERSION = version("pydantic-ai-slim")
request_parameters = TypeAdapter(ModelRequestParameters)
sdk_values = TypeAdapter(Any)


def start_planner_task(state: EnvState, *, instruction: str, config: dict[str, Any]) -> EnvState:
    """使用可序列化配置快照启动任务记录。"""
    state.start_task(
        instruction=instruction, config=Payload(format="harnessvla.task_config", format_version="1", data=to_jsonable_python(config), completeness="complete")
    )
    return state


def task_config_snapshot(arguments: Mapping[str, Any], run_config: "RunConfig") -> dict[str, Any]:
    """构造单次运行的任务配置数据。"""
    config = dict(arguments)
    shared_servers = [public_spec(spec) for spec in config.get("shared_mcp_servers", ())]
    if shared_servers:
        config["shared_mcp_servers"] = shared_servers
    else:
        config.pop("shared_mcp_servers", None)
    run = asdict(run_config)
    if run_config.mcp_servers:
        run["mcp_servers"] = [public_spec(spec) for spec in run_config.mcp_servers]
    else:
        run.pop("mcp_servers", None)
    return {"arguments": config, "run": run}


def end_planner_task(
    state: EnvState | None,
    result: PlannerResult | None,
    *,
    finish_result: dict | None,
    environment_success: bool | None,
    exception: BaseException | None,
    cancelled_reason: str | None = None,
) -> None:
    """工具清理后结束记录，区分运行结束与任务成功。"""
    if state is None:
        return
    error = result.error if result is not None else None
    completion_reason = getattr(result, "stop_reason", None)
    if exception is not None:
        error = f"{type(exception).__name__}: {exception}"
        status = "cancelled" if isinstance(exception, (KeyboardInterrupt, asyncio.CancelledError)) else "failed"
        completion_reason = "operator" if status == "cancelled" else "execution_error"
    elif cancelled_reason is not None:
        status, completion_reason = "cancelled", cancelled_reason
    elif (finish_result or {}).get("operator_aborted"):
        status, completion_reason = "cancelled", "operator"
    elif (finish_result or {}).get("operator_finished"):
        status, completion_reason = "completed", "operator_finished"
    elif completion_reason == "cancelled":
        status = "cancelled"
    elif error is not None or result is None:
        status, completion_reason = "failed", completion_reason or "planner_error"
    else:
        status = "completed"
        completion_reason = completion_reason or ("finish" if finish_result is not None else "model_output")
    state.end_task(
        status=status,
        stop_reason=completion_reason,
        result=Payload(
            format="harnessvla.task_result",
            format_version="1",
            data={
                "finish_result": finish_result,
                "environment_success": environment_success,
                "stats": result.stats if result is not None else {},
                "error": error,
            },
            completeness="complete",
        ),
    )
    try:
        path = state.save_planner_trajectory()
    except Exception:
        logger.exception("Failed to save planner trajectory")
    else:
        logger.info("Planner trajectory saved to %s", path)


def sdk_data(value: Any) -> Any:
    """规范化 SDK 快照，保留二进制附件。"""
    if isinstance(value, bytes):
        return value
    if isinstance(value, dict):
        return {key: sdk_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sdk_data(item) for item in value]
    return to_jsonable_python(value, bytes_mode="base64")


def sdk_payload(format: str, data: Any) -> Payload:
    """将 SDK 数据转为可序列化快照并保留二进制内容。"""
    return Payload(format=format, format_version=SDK_VERSION, data=sdk_data(sdk_values.dump_python(data, mode="python")), completeness="complete")


class CapturingModel(WrapperModel):
    """记录同一会话中的模型请求、响应和工具执行。"""

    def __init__(self, wrapped: Model, state: EnvState, conversation_id: str) -> None:
        super().__init__(wrapped)
        self.state = state
        self.conversation_id = conversation_id
        self.run_key: tuple[str | None, int] = (None, 0)
        self.calls: dict[tuple[str | None, int, str], ToolCallCapture] = {}

    def before_request(self, ctx: RunContext) -> None:
        self.run_key = (ctx.run_id, ctx.run_step)

    def response(self, planner_id: str, response: ModelResponse) -> None:
        """在 SDK 校验或分派前登记工具调用。"""
        for part in response.parts:
            if not isinstance(part, ToolCallPart):
                continue
            execution_missing = MissingInfo(
                "not_applicable" if part.tool_name in {"read_image", "finish"} else "not_recorded",
                "This adapter operation uses no execution model or instruction."
                if part.tool_name in {"read_image", "finish"}
                else "Robot execution metadata is not captured.",
            )
            arguments = sdk_payload("pydantic_ai.tool_args", part.args)
            if response.state in {"incomplete", "interrupted"}:
                arguments.completeness = "partial"
                arguments.missing["completion"] = MissingInfo("not_recorded", "Model stream ended before the response completed.")
            tool_id = self.state.register_tool_call(
                planner_id=planner_id,
                name=part.tool_name,
                arguments=arguments,
                source_ids={"pydantic_ai.tool_call_id": part.tool_call_id},
                missing={
                    "raw_result": MissingInfo("pending", "Waiting for execution."),
                    "feedback": MissingInfo("pending", "Waiting for the adapter."),
                    "effective_instruction": execution_missing,
                    "model_config": execution_missing,
                    "before_observation_id": MissingInfo("not_recorded", "Observation capture is not connected."),
                    "after_observation_id": MissingInfo("not_recorded", "Observation capture is not connected."),
                },
            )
            self.calls[(*self.run_key, part.tool_call_id)] = ToolCallCapture(self.state, tool_id)

    @contextmanager
    def tool(self, ctx: RunContext) -> Iterator[ToolCallCapture]:
        """物理执行结束后记录适配器异常。"""
        call = self.calls[(ctx.run_id, ctx.run_step, ctx.tool_call_id)]
        with call.bind():
            try:
                yield call
            except ModelRetry as exception:
                self.feedback(ctx, "pydantic_ai.model_retry", {"message": str(exception)})
                raise
            except BaseException:
                self.state.update_tool_call(call.tool_call_id, missing={"feedback": MissingInfo("not_recorded", "Adapter did not return feedback.")})
                raise
            finally:
                if not call.finished:
                    call.finish("failed", "Adapter exited before execution completed.")

    def feedback(self, ctx: RunContext, format: str, value: Any) -> None:
        call = self.calls[(ctx.run_id, ctx.run_step, ctx.tool_call_id)]
        self.state.update_tool_call(call.tool_call_id, feedback=sdk_payload(format, value), missing={"feedback": None})

    def settle(self, run_id: str | None, detail: str, step: int | None = None) -> None:
        """结束未分派调用并释放已完成的记录句柄。"""
        for key, call in list(self.calls.items()):
            call_run, call_step, _ = key
            if call_run != run_id or (step is not None and call_step != step):
                continue
            if not call.finished:
                call.finish("cancelled", detail)
                self.state.update_tool_call(call.tool_call_id, missing={"feedback": MissingInfo("not_applicable", detail)})
            del self.calls[key]

    def _start(self, messages: list[ModelMessage], settings: ModelSettings | None, parameters: ModelRequestParameters) -> str:
        source_ids = {"pydantic_ai.conversation_id": self.conversation_id}
        if self.run_key[0] is not None:
            source_ids["pydantic_ai.run_id"] = self.run_key[0]
        return self.state.register_planner(
            backend="api",
            request=Payload(
                format="pydantic_ai.model_request",
                format_version=SDK_VERSION,
                data={
                    "model": {"provider": self.system, "name": self.model_name},
                    "messages": sdk_data(ModelMessagesTypeAdapter.dump_python(messages, mode="python")),
                    "model_settings": to_jsonable_python(settings, bytes_mode="base64"),
                    "model_request_parameters": request_parameters.dump_python(parameters, mode="json"),
                },
                completeness="complete",
            ),
            source_ids=source_ids,
            started_at=datetime.now(timezone.utc),
            missing={"response": MissingInfo("pending", "Waiting for response.")},
        )

    def _end(self, planner_id: str, response: ModelResponse | None, error: BaseException | None) -> None:
        status = "completed"
        if error is not None:
            status = "cancelled" if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
        elif response is not None and response.state in {"incomplete", "interrupted"}:
            status = "cancelled" if response.state == "interrupted" else "failed"
        payload = None
        ids = {}
        missing = {"response": None}
        if response is not None:
            payload = Payload(
                format="pydantic_ai.model_response",
                format_version=SDK_VERSION,
                data=sdk_data(ModelMessagesTypeAdapter.dump_python([response], mode="python")[0]),
                completeness="complete" if status == "completed" else "partial",
            )
            if status != "completed":
                payload.missing["completion"] = MissingInfo("not_recorded", str(error) if error is not None and str(error) else "Response did not complete.")
            if response.provider_response_id is not None:
                ids["provider.response_id"] = response.provider_response_id
        else:
            missing["response"] = MissingInfo("capture_failed", f"{type(error).__name__}: {error}")
        self.state.update_planner(planner_id, status=status, response=payload, source_ids=ids, ended_at=datetime.now(timezone.utc), missing=missing)
        if response is not None:
            self.response(planner_id, response)

    async def request(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> ModelResponse:
        planner_id = self._start(messages, model_settings, model_request_parameters)
        try:
            response = await self.wrapped.request(messages, model_settings, model_request_parameters)
        except BaseException as exception:
            self._end(planner_id, None, exception)
            raise
        self._end(planner_id, response, None)
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext | None = None,
    ) -> AsyncIterator[StreamedResponse]:
        planner_id = self._start(messages, model_settings, model_request_parameters)
        stream = None
        error = None
        try:
            async with self.wrapped.request_stream(messages, model_settings, model_request_parameters, run_context) as stream:
                yield stream
        except BaseException as exception:
            error = exception
            raise
        finally:
            self._end(planner_id, stream.get() if stream is not None else None, error)
