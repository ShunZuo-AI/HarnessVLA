# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""解析服务地址、创建传输客户端并等待服务就绪。"""

from __future__ import annotations
import time
from typing import TYPE_CHECKING
from harnessvla.utils.run_logging import get_logger

if TYPE_CHECKING:
    from harnessvla.utils.manage_background_processes import ProcessDaemon
    from harnessvla.utils.rpc.rpc_client import RpcClient

logger = get_logger("client_utils")


def parse_endpoint(endpoint: str) -> tuple[str, str, int]:
    """将服务地址解析为协议、主机和端口。"""
    if "://" in endpoint:
        protocol, _, rest = endpoint.partition("://")
    else:
        protocol, rest = "http", endpoint
    host, _, port = rest.partition(":")
    if not host or not port:
        raise ValueError(f"endpoint must be [protocol://]host:port, got {endpoint!r}")
    return protocol, host, int(port)


def make_rpc_client(endpoint: str, *, enable_sessions: bool = False) -> "RpcClient":
    """按地址创建 HTTP 或 socket RPC 客户端。"""
    from harnessvla.utils.rpc.http_rpc import HttpRpcClient
    from harnessvla.utils.rpc.socket_rpc import SocketRpcClient

    protocol, host, port = parse_endpoint(endpoint)
    if protocol == "http":
        return HttpRpcClient(f"http://{host}:{port}", enable_sessions=enable_sessions)
    if protocol == "socket":
        return SocketRpcClient(host, port, enable_sessions=enable_sessions)
    raise ValueError(f"endpoint protocol must be http or socket, got {protocol!r}")


def wait_for_ready(client: "RpcClient", *, timeout_s: float = 300.0, poll_interval_s: float = 0.5, daemon: "ProcessDaemon | None" = None) -> None:
    """轮询健康检查，直到服务就绪或超时。"""
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        if daemon is not None:
            return_code = daemon.poll()
            if return_code is not None:
                detail = last_error if last_error is not None else "no healthz attempt yet"
                raise RuntimeError(f"{daemon.name} exited with code {return_code} before becoming ready; check its log. last healthz error: {detail}")
        try:
            client.call("healthz", timeout_s=1.0)
        except Exception as exception:
            last_error = exception
            time.sleep(poll_interval_s)
            continue
        sid = getattr(client, "_session_id", None)
        if sid is not None:
            try:
                client.call("session.register", timeout_s=30.0)
            except Exception as exception:
                raise RuntimeError(
                    f"server is reachable but session.register failed for "
                    f"sid={sid!r}: {exception}. The server process is now in a "
                    f"half-ready state; check its log."
                ) from exception
        return
    raise TimeoutError(f"server did not become ready within {timeout_s:.0f}s: {last_error}")
