# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义 RPC 客户端协议、错误和统一响应检查。"""

from __future__ import annotations
import atexit
import uuid
from typing import Any


class RpcError(RuntimeError):
    """远程方法调用失败时抛出的异常。"""

    def __init__(self, method: str, message: str, *, traceback: str | None = None):
        super().__init__(f"{method}: {message}")
        self.method = method
        self.server_traceback = traceback


class RpcClient:
    """管理 RPC 客户端传输、会话标识和退出清理。"""

    def __init__(self, *, enable_sessions: bool = False) -> None:
        self._session_id: str | None = f"rpc_{uuid.uuid4().hex}" if enable_sessions else None
        self._closed = False
        if self._session_id is not None:
            atexit.register(self.close)

    def close(self) -> None:
        """通知服务端释放当前客户端会话。"""
        if self._closed:
            return
        self._closed = True
        if self._session_id is None:
            return
        # 进程退出时服务可能已关闭，剩余会话由服务端定期回收。
        try:
            self.call("healthz", timeout_s=0.5)
            self.call("session.close", timeout_s=1.0)
        except Exception:
            return

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None, *, timeout_s: float | None = None) -> Any:
        """调用远程方法并返回结果，由传输子类实现。"""
        raise NotImplementedError


def check_response(response: Any, method: str) -> Any:
    """校验 RPC 响应，错误时抛出 RpcError。"""
    if not isinstance(response, dict):
        raise RpcError(method, f"bad response type: {type(response).__name__}")
    if not response.get("ok"):
        raise RpcError(method, str(response.get("error", "<no error message>")), traceback=response.get("traceback"))
    return response.get("result")


__all__ = ["RpcClient", "RpcError", "check_response"]
