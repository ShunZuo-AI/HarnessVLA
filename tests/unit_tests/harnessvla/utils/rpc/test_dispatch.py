# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证RPC 请求路由。"""

from __future__ import annotations
from harnessvla.utils.rpc.main_thread_serve import MainThreadServeMixin
from harnessvla.utils.rpc.rpc_facade import RpcFacade


class OverrideDispatchFacade(RpcFacade):
    """模拟不接受会话参数的 SAM3 分派方法。"""

    def _dispatch(self, method, args, kwargs):
        if method == "ping":
            return {"pong": args[0] if args else None}
        raise ValueError(f"unknown RPC method: {method!r}")


class PlainFacade(RpcFacade):
    """验证未启用会话的默认 RPC 分派。"""

    def __init__(self):
        super().__init__()
        self._rpc["ping"] = self.ping

    def ping(self, value):
        return {"pong": value}


class MTWoSessionFacade(MainThreadServeMixin, RpcFacade):
    """验证主线程处理器不接受会话参数的情况。"""

    def __init__(self):
        super().__init__()
        self._rpc["ping"] = self.ping

    def ping(self, value):
        return {"pong": value}


def test_override_dispatch_over_transports(transport, make_server_and_client):
    facade = OverrideDispatchFacade()
    with make_server_and_client(facade, transport) as rpc_client:
        assert rpc_client.call("ping", args=("hello",)) == {"pong": "hello"}


def test_plain_facade_over_transports(transport, make_server_and_client):
    facade = PlainFacade()
    with make_server_and_client(facade, transport) as client:
        assert client.call("ping", args=(42,)) == {"pong": 42}


def test_main_thread_wo_session_over_transports(transport, make_serve_in_thread):
    facade = MTWoSessionFacade()
    with make_serve_in_thread(facade, transport, enable_sessions=False) as client:
        assert client.call("ping", args=(7,)) == {"pong": 7}
