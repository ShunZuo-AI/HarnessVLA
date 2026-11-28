# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过带帧边界的 TCP socket 传输 RPC 数据。"""

from __future__ import annotations
import pickle
import shutil
import socket
import socketserver
import struct
import tempfile
from typing import Any, Callable
from harnessvla.utils.rpc.rpc_client import RpcClient, check_response
from harnessvla.utils.rpc.rpc_facade import make_error_response
from harnessvla.utils.run_logging import get_logger

logger = get_logger("socket_rpc")

default_connect_timeout_s = 10.0
default_request_timeout_s = 30.0

len_prefix = struct.Struct(">I")


def read_exact(reader, n: int) -> bytes:
    buffer = bytearray()
    while len(buffer) < n:
        chunk = reader.read(n - len(buffer))
        if not chunk:
            raise ConnectionError(f"socket closed mid-frame (read {len(buffer)}/{n} bytes)")
        buffer.extend(chunk)
    return bytes(buffer)


def read_frame(reader) -> Any:
    (length,) = len_prefix.unpack(read_exact(reader, len_prefix.size))
    return pickle.loads(read_exact(reader, length))


def write_frame(writer, obj: Any) -> None:
    # 使用 pickle 协议 4 兼容 NumPy 1/2；大块 RGB-D 数据写入临时文件以减少内存复制。
    with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as body:
        pickle.dump(obj, body, protocol=4)
        writer.write(len_prefix.pack(body.tell()))
        body.seek(0)
        shutil.copyfileobj(body, writer, length=1024 * 1024)
    writer.flush()


class SocketRpcClient(RpcClient):
    """通过独立连接发送单次 pickle RPC 请求。"""

    def __init__(self, host: str, port: int, *, enable_sessions: bool = False, connect_timeout_s: float = default_connect_timeout_s):
        super().__init__(enable_sessions=enable_sessions)
        self.host = host
        self.port = int(port)
        self.connect_timeout_s = connect_timeout_s

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None, *, timeout_s: float | None = None) -> Any:
        payload = {"method": method, "args": tuple(args), "kwargs": dict(kwargs or {}), "session_id": self._session_id}
        request_timeout_s = default_request_timeout_s if timeout_s is None else timeout_s
        with socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s) as connection_socket:
            connection_socket.settimeout(request_timeout_s)
            with connection_socket.makefile("rwb") as f:
                write_frame(f, payload)
                response = read_frame(f)
        return check_response(response, method)


class SocketRpcRequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        try:
            payload = read_frame(self.rfile)
        except Exception as exception:
            logger.debug("rpc read failed: %s", exception)
            return
        try:
            method = payload["method"]
            args = payload.get("args") or ()
            kwargs = payload.get("kwargs") or {}
            session_id = payload.get("session_id")
            if session_id is None:
                result = self.server.dispatch(method, args, kwargs)
            else:
                result = self.server.dispatch(  # type: ignore[attr-defined]
                    method, args, kwargs, session_id=session_id
                )
            error_response: dict = {"ok": True, "result": result}
        except Exception as exception:
            error_response = make_error_response(exception)
        try:
            write_frame(self.wfile, error_response)
        except Exception as exception:
            logger.debug("rpc write failed: %s", exception)


class SocketRpcServer(socketserver.ThreadingTCPServer):
    """通过 TCP 分派带长度前缀的 pickle RPC。"""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], dispatch: Callable[..., Any]):
        super().__init__(server_address, SocketRpcRequestHandler)
        self.dispatch = dispatch
