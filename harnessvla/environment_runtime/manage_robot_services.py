# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""统一管理子服务启动、等待就绪、启动失败回滚和关闭，只清理本次拥有的服务。"""

from __future__ import annotations
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from harnessvla.dashboard.dashboard_events import DashboardEventSink, RuntimeStatusEvent
from harnessvla.utils.manage_background_processes import ProcessDaemon
from harnessvla.utils.rpc import wait_for_ready

if TYPE_CHECKING:
    from harnessvla.utils.rpc import RpcClient


def stop_owned_daemons(daemons: dict[str, ProcessDaemon], dashboard_events: DashboardEventSink) -> None:
    """按逆序停止自有服务，并更新 Dashboard 状态。"""
    for component, daemon in reversed(list(daemons.items())):
        try:
            daemon.stop()
        except Exception:
            pass
        dashboard_events.emit(RuntimeStatusEvent(component, "pending"))


def try_spawn_server(
    daemons: dict[str, ProcessDaemon], dashboard_events: DashboardEventSink, component: str, spawn_fn: Callable[[], tuple[ProcessDaemon | None, RpcClient]]
) -> tuple[ProcessDaemon | None, RpcClient]:
    dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
    try:
        daemon, rpc_client = spawn_fn()
        if daemon is not None:
            daemons[component] = daemon
        return daemon, rpc_client
    except Exception as exception:
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exception))
        raise RuntimeError(f"[{component}] spawn failed: {exception}") from exception


def try_wait_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    rpc: RpcClient,
    daemon: ProcessDaemon | None,
    timeout_s: float,
    *,
    post_fn: Callable[[], Any] | None = None,
):
    try:
        wait_for_ready(rpc, daemon=daemon, timeout_s=timeout_s)
        result = None
        if post_fn is not None:
            result = post_fn()
    except Exception as exception:
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exception))
        raise RuntimeError(f"[{component}] wait / client connect failed: {exception}") from exception
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
    return result
