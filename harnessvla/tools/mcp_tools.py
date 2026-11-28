# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将外部 MCP 服务提供的工具接入当前 Toolkit。"""

from __future__ import annotations
import asyncio
import base64
import builtins
import contextlib
import json
import math
import os
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import timedelta
from typing import Any, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, create_model, model_validator
from harnessvla.tools.declare_planner_tools import MAX_TOOL_TEXT_BYTES, Tool, ToolResult
from harnessvla.tools.schedule_planner_tools import ToolCancelled, Toolkit, ToolOperation, current_tool_operation
from harnessvla.utils.mcp_servers import McpServerSpec, all_tools
from harnessvla.utils.run_logging import get_logger

logger = get_logger("mcp_tools")

#: Marks an optional argument the model did not send, so it is not forwarded
#: to the remote server as an explicit ``null``.
omitted = object()

#: Default response deadline for one MCP request. The environment variable
#: ``MCP_CALL_TIMEOUT_S`` overrides it.
DEFAULT_CALL_TIMEOUT_S = 60.0

json_types: dict[str, Any] = {"string": str, "integer": int, "number": float, "boolean": bool}


def mcp_tool_name(server_name: str, tool_name: str) -> str:
    """构造包含服务名的唯一远程工具名称。"""
    return f"{server_name}__{tool_name}"


def register_mcp_servers(toolkit: Toolkit, servers: Sequence[McpServerSpec]) -> tuple[str, ...]:
    """将尚未接入的 MCP 服务注册到工具集。"""
    registered: list[str] = []
    taken = {name.casefold() for name in toolkit._tools}
    for spec in servers:
        if spec.name in toolkit._registered_mcp_servers:
            continue
        registered.extend(
            register_server(toolkit, spec, selected=None if spec.tools == all_tools else spec.tools, sync_with_robot=spec.sync_with_robot, taken=taken)
        )
    return tuple(registered)


def register_mcp_tools(
    toolkit: Toolkit, servers: Sequence[McpServerSpec], *, tools: Mapping[str, Sequence[str]], sync_with_robot: bool | None = None
) -> tuple[str, ...]:
    """注册指定外部服务的选定工具。"""
    servers_by_name = {server.name: server for server in servers}
    unknown_servers = sorted(set(tools) - set(servers_by_name))
    if unknown_servers:
        declared = sorted(servers_by_name) or "none"
        raise ValueError(f"cannot register MCP tools from undeclared server(s) {unknown_servers}; declared servers: {declared}")

    registered: list[str] = []
    taken = {name.casefold() for name in toolkit._tools}
    for server_name, names in tools.items():
        spec = servers_by_name[server_name]
        selected = tuple(dict.fromkeys(names))
        if spec.tools != all_tools:
            allowed = set(spec.tools)
            disallowed = [name for name in selected if name not in allowed]
            if disallowed:
                raise ValueError(
                    f"cannot register MCP tool(s) {disallowed} from {server_name!r}: "
                    f"not allowed by mcp_servers.{server_name}.tools "
                    f"(allowed: {list(spec.tools)})"
                )
        sync = spec.sync_with_robot if sync_with_robot is None else sync_with_robot
        registered.extend(register_server(toolkit, spec, selected=selected, sync_with_robot=sync, taken=taken))
    return tuple(registered)


def register_server(toolkit: Toolkit, spec: McpServerSpec, *, selected: Sequence[str] | None, sync_with_robot: bool, taken: set[str]) -> list[str]:
    """发现并注册单个 MCP 服务的工具。"""
    discovered = list_remote_tools(spec)
    remote = {tool.name: tool for tool in discovered}
    if selected is None:
        names = [tool.name for tool in discovered]
    else:
        missing = [name for name in selected if name not in remote]
        if missing:
            raise ValueError(f"mcp_servers.{spec.name} did not expose tool(s) {missing}; available: {sorted(remote) or 'none'}")
        names = list(selected)

    registered: list[str] = []
    for remote_name in names:
        published_name = mcp_tool_name(spec.name, remote_name)
        if published_name.casefold() in taken:
            raise ValueError(f"cannot register MCP tool {published_name!r} from {spec.name!r}: the tool name is already registered on this toolkit")
        toolkit.add_tool(registered_tool(spec, remote[remote_name], published_name=published_name, sync_with_robot=sync_with_robot))
        taken.add(published_name.casefold())
        registered.append(published_name)

    toolkit._registered_mcp_servers.add(spec.name)
    return registered


def registered_tool(spec: McpServerSpec, tool: Any, *, published_name: str, sync_with_robot: bool) -> Tool:
    """将远程工具描述转换为本地工具声明。"""
    schema = tool.inputSchema or {"type": "object", "properties": {}}
    return Tool(
        name=published_name,
        description=tool.description or "",
        args_schema=args_model(published_name, schema),
        handler=make_handler(spec, tool.name),
        _input_schema=schema,
        # The server's advisory readOnlyHint is ignored; callers control robot
        # serialization explicitly through sync_with_robot.
        readonly=not sync_with_robot,
        preserve_result=sync_with_robot,
    )


def args_model(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """按远程参数结构构建校验模型，保留受保护字段。"""
    required = set(schema.get("required") or ())
    properties = schema.get("properties") or {}
    fields = {
        prop: (argument_annotation(prop_schema), ... if prop in required else omitted)
        for prop, prop_schema in properties.items()
        if is_valid_model_field_name(prop)
    }
    declared = frozenset(properties)

    def _reject_undeclared(value: Any) -> Any:
        if schema.get("additionalProperties") is False and isinstance(value, dict):
            undeclared = sorted(set(value) - declared)
            if undeclared:
                raise ValueError(f"undeclared argument(s) {undeclared}: the remote schema sets additionalProperties: false")
        return value

    return create_model(
        f"{name}Args",
        __config__=ConfigDict(extra="allow", allow_inf_nan=False),
        __validators__={"reject_undeclared": model_validator(mode="before")(_reject_undeclared)},
        **fields,
    )


def is_valid_model_field_name(name: str) -> bool:
    """判断名称是否可作为 Pydantic 模型字段。"""
    return not name.startswith("_") and not hasattr(BaseModel, name)


def argument_annotation(schema: Any) -> Any:
    """将 JSON Schema 属性转换为校验类型。"""
    if not isinstance(schema, dict):
        return Any
    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and enum_values and all(isinstance(item, (str, int, bool, type(None))) for item in enum_values):
        return Literal[tuple(enum_values)]
    kind = schema.get("type")
    if isinstance(kind, list):
        kinds = [item for item in kind if item != "null"]
        if not kinds:
            return Any
        annotations = tuple(kind_annotation(item, schema) for item in kinds)
        annotation = annotations[0] if len(annotations) == 1 else Union[annotations]
        return Optional[annotation] if len(kinds) != len(kind) else annotation
    return kind_annotation(kind, schema)


def kind_annotation(kind: Any, schema: dict[str, Any]) -> Any:
    """将 JSON Schema 类型转换为 Python 类型。"""
    if kind == "array":
        return list[argument_annotation(schema.get("items"))]
    if kind == "object":
        return dict[str, Any]
    return json_types.get(kind, Any)


def make_handler(spec: McpServerSpec, name: str) -> Callable[..., ToolResult]:
    """构造远程工具的同步处理函数。"""

    def handler(**arguments: Any) -> ToolResult:
        sent = {key: value for key, value in arguments.items() if value is not omitted}
        result = call_remote_tool(spec, name, sent)
        return ToolResult(data=result_payload(result), images=result_images(result))

    return handler


async def _list_tools(session: Any, *, timeout_s: float) -> list[Any]:
    """在单次请求期限内读取全部工具列表页。"""

    async def collect() -> list[Any]:
        tools: list[Any] = []
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            page = await session.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.nextCursor
            if not cursor or cursor in seen:
                return tools
            seen.add(cursor)

    try:
        return await asyncio.wait_for(collect(), timeout=timeout_s)
    except asyncio.TimeoutError:
        raise TimeoutError(f"tools/list did not finish within {timeout_s:g}s") from None


def list_remote_tools(spec: McpServerSpec) -> list[Any]:
    """按分页读取服务公开的全部工具描述。"""
    deadline = call_timeout_s(spec)
    return _run_remote(spec, lambda session: _list_tools(session, timeout_s=deadline))


def call_remote_tool(spec: McpServerSpec, name: str, arguments: dict[str, Any]) -> Any:
    """调用远程工具并返回 MCP 原生结果。"""

    async def call(session: Any) -> Any:
        return await session.call_tool(name, arguments)

    return _run_remote(spec, call)


def mcp_client() -> tuple[Any, Any]:
    """延迟加载 MCP 客户端，保持基础模块导入轻量。"""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    return ClientSession, streamablehttp_client


def call_timeout_s(spec: McpServerSpec | None = None) -> float:
    """计算单次 MCP 请求的超时时间。"""
    if spec is not None and spec.timeout_s is not None:
        return spec.timeout_s
    raw = os.environ.get("MCP_CALL_TIMEOUT_S")
    if raw is None:
        return DEFAULT_CALL_TIMEOUT_S
    try:
        timeout_s = float(raw)
    except ValueError as exception:
        raise ValueError(f"MCP_CALL_TIMEOUT_S must be a number of seconds, got {raw!r}") from exception
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"MCP_CALL_TIMEOUT_S must be a positive finite number, got {raw!r}")
    return timeout_s


def exception_group_types() -> tuple[type[BaseException], ...]:
    """返回当前 Python 支持的异常组类型。"""
    builtin_group = getattr(builtins, "BaseExceptionGroup", None)
    if builtin_group is not None:
        return (builtin_group,)
    try:  # pragma: no cover - Python 3.10
        from exceptiongroup import BaseExceptionGroup
    except ImportError:  # pragma: no cover - keep the raw group text
        return ()
    return (BaseExceptionGroup,)  # pragma: no cover - Python 3.10


EXCEPTION_GROUP_TYPES = exception_group_types()


def leaf_error(exc: BaseException) -> BaseException:
    """展开只有单个根因的传输异常组。"""
    while isinstance(exc, EXCEPTION_GROUP_TYPES) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


async def run_remote(spec: McpServerSpec, action: Callable[[Any], Awaitable[Any]], *, operation: ToolOperation | None = None) -> Any:
    """创建 MCP 会话执行操作，支持超时与取消。"""
    if operation is not None and operation.cancel_event.is_set():
        raise ToolCancelled("tool operation interrupted")

    client_session_type, streamablehttp_client = mcp_client()
    headers = dict(spec.headers) or None
    timeout = timedelta(seconds=call_timeout_s(spec))
    # HTTP 超时略大于 MCP 会话超时，避免两个超时异常竞争。
    sse_read_timeout = timeout + timedelta(seconds=5)

    loop = asyncio.get_running_loop()
    task = asyncio.current_task(loop)
    unregister: Callable[[], None] | None = None
    if operation is not None and task is not None:

        def _request_cancel() -> None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

        unregister = operation.on_cancel(_request_cancel)

    try:
        async with streamablehttp_client(spec.url, headers=headers, timeout=timeout, sse_read_timeout=sse_read_timeout, terminate_on_close=False) as (
            read,
            write,
            _,
        ):
            async with client_session_type(read, write, read_timeout_seconds=timeout) as session:
                await session.initialize()
                return await action(session)
    except asyncio.CancelledError:
        if operation is not None and operation.cancel_event.is_set():
            raise ToolCancelled("tool operation interrupted") from None
        raise
    except EXCEPTION_GROUP_TYPES as exc:
        if operation is not None and operation.cancel_event.is_set():
            raise ToolCancelled("tool operation interrupted") from None
        raise leaf_error(exc) from None
    finally:
        if unregister is not None:
            unregister()


def _run_remote(spec: McpServerSpec, action: Callable[[Any], Awaitable[Any]]) -> Any:
    """在同步工具代码中等待远程异步调用完成。"""
    operation = current_tool_operation()

    def run() -> Any:
        return asyncio.run(run_remote(spec, action, operation=operation))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run()

    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = run()
        except BaseException as exception:  # noqa: BLE001 - re-raised on the caller
            outcome["error"] = exception

    thread = threading.Thread(target=target, name=f"mcp-{spec.name}", daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def result_images(result: Any) -> list[bytes]:
    """将 PNG 内容块解码为工具图像数据。"""
    images: list[bytes] = []
    for block in result.content or []:
        if getattr(block, "type", None) != "image" or getattr(block, "mimeType", None) != "image/png":
            continue
        try:
            encoded = "".join(block.data.split())
            images.append(base64.b64decode(encoded, validate=True))
        except ValueError as exception:
            logger.warning("MCP tool returned image/png with invalid base64: %s", exception)
    return images


def cap_result_text(text: str, limit: int = MAX_TOOL_TEXT_BYTES) -> str:
    """按 UTF-8 字节数截断外部文本。"""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    suffix = "\n[truncated]"
    budget = limit - len(suffix.encode("utf-8"))
    if budget < 0:
        return encoded[:limit].decode("utf-8", errors="ignore")
    return encoded[:budget].decode("utf-8", errors="ignore") + suffix


def bounded_json(value: Any) -> Any:
    """小型 JSON 保留结构，大型结果转换为限长文本。"""
    serialized = json.dumps(value)
    if len(serialized.encode("utf-8")) <= MAX_TOOL_TEXT_BYTES:
        return value
    return cap_result_text(serialized)


def block_metadata(block: Any) -> dict[str, Any]:
    """生成未转发内容块的摘要，不包含原始数据。"""
    metadata = block.model_dump(mode="json", exclude_none=True)
    for mapping in (metadata, metadata.get("resource")):
        if isinstance(mapping, dict):
            for key in ("data", "blob", "text"):
                mapping.pop(key, None)
    metadata["notice"] = "only text and image/png content is forwarded to the model"
    return metadata


def result_payload(result: Any) -> dict[str, Any]:
    """将 MCP 结果转换为限长、可序列化的工具数据。"""
    texts: list[str] = []
    blocks: list[dict[str, Any]] = []
    for block in result.content or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            texts.append(block.text)
            continue
        if kind == "image" and getattr(block, "mimeType", None) == "image/png":
            continue
        blocks.append(block_metadata(block))

    payload: dict[str, Any] = {}
    if texts:
        payload["text"] = cap_result_text("\n".join(texts))
    if blocks:
        payload["content"] = bounded_json(blocks)
    if result.structuredContent is not None:
        payload["structured_content"] = bounded_json(result.structuredContent)
    if result.isError:
        payload["error"] = cap_result_text(payload.get("text") or "MCP tool reported an error")
    return payload
