# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 isolate_run_logging、transport、make_server_and_client 等夹具。

Shared logging isolation and loopback RPC fixtures."""

import threading
from contextlib import contextmanager
import pytest
from harnessvla.utils import run_logging as run_logging
from harnessvla.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer
from harnessvla.utils.rpc.socket_rpc import SocketRpcClient, SocketRpcServer

transports = ["socket", "http"]


@pytest.fixture(autouse=True)
def isolate_run_logging(monkeypatch):
    """测试结束后恢复进程日志配置。"""
    logger = run_logging.get_logger()
    handlers = list(logger.handlers)
    level, propagate = logger.level, logger.propagate
    monkeypatch.setattr(run_logging, "_log_initialized", run_logging._log_initialized)
    monkeypatch.setattr(run_logging, "_output_dir", run_logging._output_dir)
    try:
        yield
    finally:
        for handler in logger.handlers:
            if handler not in handlers:
                handler.close()
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.fixture(params=transports)
def transport(request):
    return request.param


@pytest.fixture
def make_server_and_client():
    """在本地回环传输上启动服务并提供客户端。"""

    @contextmanager
    def _ctx(facade, transport, *, enable_sessions=False):
        if transport == "socket":
            server = SocketRpcServer(("127.0.0.1", 0), facade._dispatch)
        else:
            server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            if transport == "socket":
                socket_rpc_client = SocketRpcClient("127.0.0.1", port, enable_sessions=enable_sessions)
            else:
                socket_rpc_client = HttpRpcClient(f"http://127.0.0.1:{port}", enable_sessions=enable_sessions)
            yield socket_rpc_client
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    return _ctx
