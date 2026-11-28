# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证RPC 会话的建立与释放。"""

from __future__ import annotations
import pytest
from harnessvla.utils.rpc.client_utils import wait_for_ready
from harnessvla.utils.rpc.main_thread_serve import MainThreadServeMixin
from harnessvla.utils.rpc.rpc_client import RpcError
from harnessvla.utils.rpc.rpc_facade import RpcFacade


class SessionFacade(RpcFacade):
    """启用会话并记录会话注入及清理。"""

    def __init__(self):
        super().__init__(enable_sessions=True)
        self._rpc["ping"] = self.ping
        self.received_sessions: list[str | None] = []
        self.dropped_sessions: list[str] = []

    def ping(self, value, *, session_id=None):
        self.received_sessions.append(session_id)
        return {"pong": value}

    def _on_session_drop(self, session_id):
        self.dropped_sessions.append(session_id)


class MTWSessionFacade(MainThreadServeMixin, RpcFacade):
    """在主线程启用会话并记录注入及清理。"""

    def __init__(self):
        super().__init__(enable_sessions=True)
        self._rpc["ping"] = self.ping
        self.received_sessions: list[str | None] = []
        self.dropped_sessions: list[str] = []

    def ping(self, value, *, session_id=None):
        self.received_sessions.append(session_id)
        return {"pong": value}

    def _on_session_drop(self, session_id):
        self.dropped_sessions.append(session_id)


def assert_session_opens_and_rejects_calls_after_close(client, facade):
    assert client._session_id is not None
    wait_for_ready(client, timeout_s=10.0)  # registers the session

    assert client.call("ping", args=("hi",)) == {"pong": "hi"}
    # the server injects the caller's session id into the handler
    assert facade.received_sessions == [client._session_id]

    client.call("session.close")
    # closing the session fires the cleanup hook
    assert facade.dropped_sessions == [client._session_id]

    # an unregistered session is rejected on the next call
    with pytest.raises(RpcError, match="session not found"):
        client.call("ping", args=("hi",))


def test_session_lifecycle_over_transports(transport, make_server_and_client):
    facade = SessionFacade()
    with make_server_and_client(facade, transport, enable_sessions=True) as client:
        assert_session_opens_and_rejects_calls_after_close(client, facade)


def test_main_thread_session_lifecycle_over_transports(transport, make_serve_in_thread):
    facade = MTWSessionFacade()
    with make_serve_in_thread(facade, transport, enable_sessions=True) as client:
        assert_session_opens_and_rejects_calls_after_close(client, facade)
