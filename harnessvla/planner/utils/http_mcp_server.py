# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""把 Toolkit 包装成 MCP HTTP 服务，让 Codex 等规划器可以调用机器人工具。"""

from __future__ import annotations
import asyncio
import base64
import socket
import threading
from collections.abc import Callable
from typing import Any
import httpx
import uvicorn
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from harnessvla.planner.planner_interface import execute_tool
from harnessvla.session import MissingInfo, Payload
from harnessvla.session.env_capture import ToolCallCapture
from harnessvla.tools import ToolResult
from harnessvla.tools.schedule_planner_tools import Toolkit
from harnessvla.utils.run_logging import get_logger
from harnessvla.utils.substitute_template_variables import substitute

logger = get_logger("http_mcp_server")

SERVER_NAME = "harnessvla"


def mcp_result(result: ToolResult) -> dict[str, Any]:
    """在适配边界将原生结果转换为 MCP 文本与 PNG。"""
    return {
        "content": [
            {"type": "text", "text": result.to_text()},
            *[{"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": "image/png"} for data in result.images],
        ],
        "isError": result.is_error,
    }


def strip_mcp_prefix(name: str) -> str:
    """去掉 HarnessVLA MCP 命名空间，其他名称原样返回。"""
    prefix = f"mcp__{SERVER_NAME}__"
    if name.startswith(prefix):
        return name[len(prefix) :]
    return name


def build_mcp_server(toolkit: Toolkit, on_tool_result: Callable[[str, dict[str, Any], ToolResult], None] | None = None) -> Server:
    """通过 MCP 公开原生工具声明，由工具集负责校验。"""
    mcp_app: Server = Server(SERVER_NAME, version="0.1.0")
    finished = False
    try:
        state = toolkit.state
    except RuntimeError:
        state = None

    @mcp_app.list_tools()
    async def _list_tools() -> list[types.Tool]:
        tools: list[types.Tool] = []
        for declaration in toolkit.list_tools():
            tools.append(types.Tool(name=declaration.name, description=str(declaration.description), inputSchema=substitute(declaration.input_schema)))
        return tools

    @mcp_app.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        nonlocal finished
        lookup = strip_mcp_prefix(name)
        arguments = arguments or {}
        if finished:
            tr = ToolResult(data={"error": "The agent session has already finished."})
            result = types.CallToolResult(**mcp_result(tr))
        elif state is None or state.get_task() is None:
            tr = await execute_tool(toolkit, lookup, arguments)
            result = types.CallToolResult(**mcp_result(tr))
        else:
            meta = mcp_app.request_context.meta
            bridge_id = meta.model_dump().get("codex_bridge_mcp_call_id") if meta is not None else None
            tool_id = state.register_tool_call(
                planner_id=None,
                origin="unknown",
                name=lookup,
                arguments=Payload("mcp.tool_args", arguments, completeness="complete"),
                source_ids={"codex_bridge_mcp_call_id": bridge_id} if isinstance(bridge_id, str) else {},
                missing={
                    "planner_id": MissingInfo("pending", "Waiting for native trace association."),
                    "raw_result": MissingInfo("pending", "Waiting for execution."),
                    "feedback": MissingInfo("pending", "Waiting for the MCP adapter."),
                },
            )
            capture = ToolCallCapture(state, tool_id)
            with capture.bind():
                try:
                    tr = await execute_tool(toolkit, lookup, arguments)
                    result = types.CallToolResult(**mcp_result(tr))
                except BaseException as exc:
                    if not capture.finished:
                        capture.finish(
                            "cancelled" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed", f"{type(exc).__name__}: {exc}"
                        )
                    state.update_tool_call(tool_id, missing={"feedback": MissingInfo("not_recorded", "MCP adapter did not return feedback.")})
                    raise
                if not capture.finished:
                    capture.finish("failed", str(tr.data.get("error", "")))
                state.update_tool_call(
                    tool_id,
                    feedback=Payload(
                        "mcp.call_tool_result",
                        result.model_dump(mode="json", by_alias=True, exclude_none=True),
                        completeness="complete",
                        base64_paths={f"/content/{index}/data": "" for index, content in enumerate(result.content) if isinstance(content, types.ImageContent)},
                    ),
                    missing={"feedback": None},
                )
        if lookup == "finish" and not tr.is_error and tr.data.get("_finish") is True:
            finished = True
        if on_tool_result is not None:
            on_tool_result(lookup, arguments, tr)
        return result

    return mcp_app


def build_asgi_app(toolkit: Toolkit, on_tool_result: Callable[[str, dict[str, Any], ToolResult], None] | None = None) -> Any:
    """构造支持流式 HTTP 的 MCP ASGI 应用。"""
    session_manager = StreamableHTTPSessionManager(app=build_mcp_server(toolkit, on_tool_result), stateless=True, json_response=True)

    # minimal ASGI wrapper
    async def asgi_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    async with session_manager.run():
                        await send({"type": "lifespan.startup.complete"})
                        shutdown_event = await receive()
                        # 使用显式校验，避免 python -O 移除协议检查。
                        if shutdown_event["type"] != "lifespan.shutdown":
                            break
                        await send({"type": "lifespan.shutdown.complete"})
                    break
                if event["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    break
            return
        if scope["type"] == "http":
            await session_manager.handle_request(scope, receive, send)

    return asgi_app


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def wait_for_ready(url: str, *, timeout_s: float) -> None:
    """发送 MCP 初始化请求，连接失败时重试。"""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "hc", "version": "0"}},
    }
    transport = httpx.HTTPTransport(retries=10)
    with httpx.Client(transport=transport, timeout=httpx.Timeout(timeout_s, connect=2), trust_env=False) as c:
        response = c.post(url, json=body, headers={"Accept": "application/json"})
        body_preview = response.text[:200]
        if not (response.is_success and "result" in response.json()):
            raise RuntimeError(f"HttpMcpServer not ready: code: {response.status_code}; content: {body_preview}")


class HttpMcpServer:
    """在独立线程和事件循环中启动 MCP HTTP 服务。"""

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        path: str = "/mcp",
        on_tool_result: Callable[[str, dict[str, Any], ToolResult], None] | None = None,
    ) -> None:
        self._toolkit = toolkit
        self._on_tool_result = on_tool_result
        self._host = host
        self._port = port or _pick_free_port(host)
        self._path = path if path.startswith("/") else f"/{path}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}{self._path}/"

    def start(self, *, ready_timeout_s: float = 30.0) -> str:
        """后台启动 uvicorn，等待服务可用后返回。"""
        if self._thread is not None:
            return self.url

        app = build_asgi_app(self._toolkit, self._on_tool_result)

        config = uvicorn.Config(app, host=self._host, port=self._port, log_level="warning", access_log=False, lifespan="on")
        self._server = uvicorn.Server(config)

        self._thread = threading.Thread(target=self._server.run, name="mcp-http-server", daemon=True)
        self._thread.start()

        wait_for_ready(self.url, timeout_s=ready_timeout_s)
        logger.info("HttpMcpServer ready at %s", self.url)
        return self.url

    def stop(self, *, timeout_s: float = 5.0) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                logger.warning("HttpMcpServer thread did not exit within %.1fs; leaving references intact", timeout_s)
        self._server = None
        self._thread = None
