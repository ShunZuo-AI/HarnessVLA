# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 make_serve_in_thread 等夹具。

Shared fixtures for the RPC dispatch tests."""

from __future__ import annotations
import socket
import threading
import time
from contextlib import contextmanager
import pytest
from harnessvla.utils.manage_background_processes import pick_free_port
from harnessvla.utils.rpc.http_rpc import HttpRpcClient
from harnessvla.utils.rpc.socket_rpc import SocketRpcClient


@pytest.fixture
def make_serve_in_thread():
    """启动主线程分派服务并提供客户端。"""

    @contextmanager
    def _ctx(facade, transport, *, enable_sessions):
        port = pick_free_port()

        def run():
            facade.serve(
                transport=transport,
                host="127.0.0.1",
                port=port,
                parent_watch=False,
                session_sweep_s=60.0,  # required when sessions are enabled
            )

        t = threading.Thread(target=run, daemon=True)
        t.start()
        deadline = time.monotonic() + 10.0
        while True:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("server did not become ready")
                time.sleep(0.01)
        if transport == "socket":
            socket_rpc_client = SocketRpcClient("127.0.0.1", port, enable_sessions=enable_sessions)
        else:
            socket_rpc_client = HttpRpcClient(f"http://127.0.0.1:{port}", enable_sessions=enable_sessions)
        try:
            yield socket_rpc_client
        finally:
            try:
                socket_rpc_client.call("shutdown", timeout_s=2.0)
            except Exception:
                pass
            t.join(timeout=5.0)

    return _ctx
