# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过 HTTP 传输 RPC 请求和响应，处理 NumPy 数据。"""

from __future__ import annotations
import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
import numpy as np
from harnessvla.utils.rpc.rpc_client import RpcClient, RpcError, check_response
from harnessvla.utils.rpc.rpc_facade import make_error_response
from harnessvla.utils.run_logging import get_logger

default_timeout_s = 30.0
direct_hosts = frozenset({"127.0.0.1", "localhost"})

logger = get_logger("http_rpc")


def is_direct_url(url: str) -> bool:
    """判断地址是否必须绕过 HTTP 代理。"""
    hostname = urllib.parse.urlsplit(url).hostname
    return hostname is not None and hostname.lower() in direct_hosts


def from_json(obj: Any) -> Any:
    """将带类型标记的 JSON 数据还原为 NumPy 数组或标量。"""
    if isinstance(obj, dict):
        if "__ndarray__" in obj and set(obj) <= {"__ndarray__", "dtype", "shape"}:
            raw = base64.b64decode(obj["__ndarray__"])
            array = np.frombuffer(raw, dtype=obj.get("dtype"))
            # 复制只读缓冲区，使返回数组可修改。
            return array.reshape(obj.get("shape", (-1,))).copy()
        if "__npscalar__" in obj and set(obj) <= {"__npscalar__", "dtype"}:
            return np.dtype(obj["dtype"]).type(obj["__npscalar__"])
        return {k: from_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [from_json(v) for v in obj]
    return obj


class HttpRpcClient(RpcClient):
    """通过 HTTP POST 调用 RPC，本机地址绕过代理。"""

    def __init__(self, base_url: str, *, enable_sessions: bool = False) -> None:
        super().__init__(enable_sessions=enable_sessions)
        self._base_url = base_url.rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if is_direct_url(self._base_url) else None

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None, *, timeout_s: float | None = None) -> Any:
        """通过 HTTP POST 调用远程方法并返回结果。"""
        payload = {"method": method, "args": list(args), "kwargs": kwargs or {}, "session_id": self._session_id}
        body = json.dumps(payload, cls=NumpyEncoder).encode("utf-8")
        url = f"{self._base_url}/call"
        request_timeout = timeout_s if timeout_s is not None else default_timeout_s

        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            open_request = self._opener.open if self._opener else urllib.request.urlopen
            with open_request(request, timeout=request_timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exception:
            # HTTPError is an OSError subclass; catch first so we can parse
            # the ok=False body the server sent alongside the status code.
            raw = exception.read()
        except OSError as exception:
            raise RpcError(method, f"HTTP request failed: {exception}") from exception

        try:
            response = from_json(json.loads(raw))
        except json.JSONDecodeError as exception:
            raise RpcError(method, f"invalid JSON response: {exception}") from exception

        return check_response(response, method)


#  Server


class NumpyEncoder(json.JSONEncoder):
    """编码 NumPy 类型标记，保证解码后类型一致。"""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {"__ndarray__": base64.b64encode(obj.tobytes()).decode("ascii"), "dtype": str(obj.dtype), "shape": list(obj.shape)}
        if isinstance(obj, np.generic):
            item = obj.item()
            # boolean, int, unsigned int, float
            if obj.dtype.kind in "biuf" and isinstance(item, (bool, int, float)):
                return {"__npscalar__": item, "dtype": str(obj.dtype)}
        return super().default(obj)


class HttpRpcHandler(BaseHTTPRequestHandler):
    """接收 JSON RPC 请求并分派给服务处理器。"""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        if self.path != "/call":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            request = json.loads(body)
            method = request["method"]
            args = tuple(from_json(v) for v in request.get("args", []))
            kwargs = {k: from_json(v) for k, v in request.get("kwargs", {}).items()}
            session_id = request.get("session_id")
            if session_id is None:
                result = self.server.dispatch(method, args, kwargs)
            else:
                result = self.server.dispatch(  # type: ignore[attr-defined]
                    method, args, kwargs, session_id=session_id
                )
            error_response: dict = {"ok": True, "result": result}
        except Exception as exception:
            error_response = make_error_response(exception)

        # Always 200; failures are described inside the body via ok=False.
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            self.wfile.write(json.dumps(error_response, cls=NumpyEncoder).encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError) as exception:
            # Client went away mid-response — log for visibility and move on.
            logger.debug("rpc http write failed: %s", exception)


class HttpRpcServer(ThreadingHTTPServer):
    """提供可替换 socket 服务的 HTTP RPC 接口。"""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], dispatch: Callable[..., Any]) -> None:
        super().__init__(server_address, HttpRpcHandler)
        self.dispatch = dispatch
