# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将收到的 RPC 放到主线程执行，满足 Isaac Sim 等仿真器的线程约束。"""

from __future__ import annotations
import queue
import threading
import traceback
from typing import Any, Literal
from harnessvla.utils.manage_background_processes import watch_parent_death


class MainThreadServeMixin:
    """将业务请求放入队列，在主线程统一执行。"""

    def _dispatch_main_thread(self, method: str, args: tuple, kwargs: dict, *, session_id: str | None = None) -> Any:
        """将传输线程请求转交给主线程。"""
        result = self._builtin_dispatch(method, args, kwargs)
        if result is not None:
            if method == "shutdown":
                self._main_thread_queue.put(None)  # sentinel: wake the consumer loop
            return result
        event = threading.Event()
        request: dict = {"method": method, "args": args, "kwargs": kwargs, "session_id": session_id, "result": None, "error": None}
        self._main_thread_queue.put((event, request))
        event.wait()
        if request["error"]:
            raise RuntimeError(request["error"])
        return request["result"]

    def serve(self, *, transport: Literal["socket", "http"], host: str, port: int, parent_watch: bool = False, session_sweep_s: float | None = None) -> None:
        """启动 RPC 服务，在主线程执行请求。"""
        self._main_thread_queue: "queue.Queue[tuple[threading.Event, dict] | None]" = queue.Queue()
        server = self._bind_and_announce(transport, host, port, self._dispatch_main_thread)
        if self._enable_sessions and (session_sweep_s is None or session_sweep_s <= 0):
            raise ValueError(f"session_sweep_s must be > 0 for sessions; the sweep thread enforces idle timeout, got {session_sweep_s!r}")
        watcher = watch_parent_death(self._shutdown_event.set) if parent_watch else None
        if self._enable_sessions:
            threading.Thread(target=self._sweep_sessions, args=(session_sweep_s,), daemon=True, name="rpc-session-sweep").start()

        # 在主线程轮询队列，同时响应停止事件和关闭哨兵。
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            while not self._shutdown_event.is_set():
                try:
                    item = self._main_thread_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                event, request = item
                try:
                    request["result"] = self._dispatch(request["method"], request["args"], request["kwargs"], session_id=request["session_id"])
                except Exception:
                    request["error"] = traceback.format_exc()
                event.set()
        finally:
            if watcher is not None:
                watcher.close()
            server.shutdown()
            server.server_close()
            self.close()


__all__ = ["MainThreadServeMixin"]
