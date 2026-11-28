# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""实现 RPC 服务端公共接口、健康检查、关闭和请求分发。"""

from __future__ import annotations
import threading
import time
import traceback
from typing import Any, Callable, Literal
from harnessvla.utils.reader_writer_lock import RWLock
from harnessvla.utils.rpc.rpc_client import RpcError
from harnessvla.utils.run_logging import get_logger

logger = get_logger("rpc_facade")

default_session_timeout_s = 3600.0


def make_error_response(exc: Exception) -> dict:
    """将捕获异常封装为统一错误响应。"""

    return {"ok": False, "error": str(exc), "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))}


class RpcFacade:
    """管理 RPC 路由、读写锁和可选会话。"""

    def __init__(self, *, enable_sessions: bool = False, session_timeout_s: float = default_session_timeout_s) -> None:
        self._enable_sessions = enable_sessions
        self._session_timeout_s = float(session_timeout_s)
        self._shutdown_event = threading.Event()
        self._session_lock = threading.Lock()
        self._sessions: dict[str, float] = {}
        self._dispatch_lock = RWLock()
        self._rpc: dict[str, Callable] = {}
        self._readonly_methods: set[str] = set()

    def close(self) -> None:
        """释放子类持有的服务资源。"""
        pass

    def _builtin_dispatch(self, method: str, args: tuple, kwargs: dict) -> Any:
        """处理健康检查和关闭等框架方法。"""
        if method == "healthz":
            return {"status": "ok"}
        if method == "shutdown":
            with self._dispatch_lock.write():
                self._shutdown_event.set()
            return {"ok": True}
        return None

    def _dispatch(self, method: str, args: tuple, kwargs: dict, *, session_id: str | None = None) -> Any:
        """按路由表分派业务请求，只读方法共享锁。"""
        result = self._builtin_dispatch(method, args, kwargs)
        if result is not None:
            return result
        if self._enable_sessions:
            if session_id is None:
                raise RpcError(method, "this server requires a bound session: call session.register first")
            if method == "session.register":
                return self.register_session(session_id)
            if method == "session.close":
                return self.drop_session(session_id)
            self._touch_session(session_id)
            return self._dispatch_session(method, args, kwargs, session_id=session_id)
        return self._dispatch_nosession(method, args, kwargs)

    def _dispatch_nosession(self, method: str, args: tuple, kwargs: dict) -> Any:
        handler = self._rpc.get(method)
        if handler is None:
            raise ValueError(f"unknown RPC method: {method!r}")
        if method in self._readonly_methods:
            with self._dispatch_lock.read():
                return handler(*args, **kwargs)
        with self._dispatch_lock.write():
            return handler(*args, **kwargs)

    def _dispatch_session(self, method: str, args: tuple, kwargs: dict, *, session_id: str | None = None) -> Any:
        handler = self._rpc.get(method)
        if handler is None:
            raise ValueError(f"unknown RPC method: {method!r}")
        if method in self._readonly_methods:
            with self._dispatch_lock.read():
                return handler(*args, **kwargs, session_id=session_id)
        with self._dispatch_lock.write():
            return handler(*args, **kwargs, session_id=session_id)

    def register_session(self, session_id: str) -> dict:
        """注册或刷新会话，空闲超时由服务端配置。"""
        if not isinstance(session_id, str) or not session_id:
            raise ValueError(f"session_id must be a non-empty string, got {session_id!r}")
        with self._session_lock:
            self._sessions[session_id] = time.monotonic()
        return {"ok": True, "session_id": session_id}

    def drop_session(self, session_id: str) -> dict:
        """删除会话并执行清理钩子。"""
        with self._session_lock:
            existed = self._sessions.pop(session_id, None) is not None
            if existed:
                with self._dispatch_lock.write():
                    try:
                        self._on_session_drop(session_id)
                    except Exception:
                        logger.warning("session %s close: cleanup hook failed", session_id, exc_info=True)
        return {"ok": True, "session_id": session_id}

    def _touch_session(self, session_id: str) -> None:
        """刷新会话活动时间，未知会话抛出错误。"""
        with self._session_lock:
            last = self._sessions.get(session_id)
            if last is None:
                raise RpcError("session", f"session not found: {session_id}")
            self._sessions[session_id] = time.monotonic()

    def _on_session_drop(self, session_id: str) -> None:
        """会话删除或过期时清理模型状态。"""

    def _expire_session(self, session_id: str) -> None:
        """删除空闲超时的会话并清理资源。"""
        with self._session_lock:
            last = self._sessions.get(session_id)
            if last is None:
                return
            if (time.monotonic() - last) <= self._session_timeout_s:
                return
            self._sessions.pop(session_id, None)
            with self._dispatch_lock.write():
                self._on_session_drop(session_id)

    def _sweep_sessions(self, interval_s: float) -> None:
        """按指定间隔清理过期会话。"""
        while not self._shutdown_event.wait(interval_s):
            now = time.monotonic()
            with self._session_lock:
                expired = [session_id for session_id, last in self._sessions.items() if (now - last) > self._session_timeout_s]
            for session_id in expired:
                try:
                    self._expire_session(session_id)
                except Exception:
                    logger.warning("session sweep: drop %s failed", session_id, exc_info=True)

    def _bind_and_announce(self, transport: Literal["socket", "http"], host: str, port: int, dispatch: Callable[..., Any]):
        """绑定传输服务并输出监听地址。"""
        from harnessvla.utils.rpc.http_rpc import HttpRpcServer
        from harnessvla.utils.rpc.socket_rpc import SocketRpcServer

        server_cls = HttpRpcServer if transport == "http" else SocketRpcServer
        server = server_cls((host, port), dispatch)
        bound_host, bound_port = server.server_address
        client_host = "127.0.0.1" if bound_host == "0.0.0.0" else bound_host
        url = f"{transport}://{client_host}:{bound_port}"
        print(f"RPC server listening on {url}", flush=True)
        logger.info("RPC server listening on %s", url)
        return server

    def serve(self, *, transport: Literal["socket", "http"], host: str, port: int, parent_watch: bool = False, session_sweep_s: float | None = None) -> None:
        """启动 RPC 服务，监听父进程并在退出时清理资源。"""
        from harnessvla.utils.manage_background_processes import watch_parent_death

        server = self._bind_and_announce(transport, host, port, self._dispatch)

        if self._enable_sessions and (session_sweep_s is None or session_sweep_s <= 0):
            raise ValueError(f"session_sweep_s must be > 0 for sessions; the sweep thread enforces idle timeout, got {session_sweep_s!r}")
        watcher = watch_parent_death(self._shutdown_event.set) if parent_watch else None
        if self._enable_sessions:
            threading.Thread(target=self._sweep_sessions, args=(session_sweep_s,), daemon=True, name="rpc-session-sweep").start()
        try:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self._shutdown_event.wait()
        finally:
            if watcher is not None:
                watcher.close()
            server.shutdown()
            server.server_close()
            self.close()


__all__ = ["RpcFacade", "make_error_response"]
