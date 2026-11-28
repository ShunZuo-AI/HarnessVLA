# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""协调长时间 Dashboard 会话中的多个顺序任务与生命周期。"""

from __future__ import annotations
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from harnessvla.dashboard.dashboard_runtime_state import ClaimedTask, DashboardState
from harnessvla.utils.run_logging import get_logger

if TYPE_CHECKING:
    from harnessvla.utils.manage_background_processes import ProcessDaemon

logger = get_logger("dashboard_session")


class DashboardSessionController:
    """管理共享服务，逐个执行已领取任务。"""

    def __init__(
        self,
        *,
        state: DashboardState,
        start_shared: Callable[[], tuple[list[ProcessDaemon], dict[str, Any]]],
        run_task: Callable[[ClaimedTask, dict[str, Any]], BaseException | str | None],
    ) -> None:
        self._state = state
        self._start_shared = start_shared
        self._run_task = run_task

    def run(self) -> None:
        """启动共享服务并持续处理最新任务命令。"""
        shared_daemons: list[ProcessDaemon] = []
        try:
            try:
                shared_daemons, shared_runtime_kwargs = self._start_shared()
            except Exception as exception:
                self._state.fail_session(exception)
                return

            self._state.shared_services_ready()
            while True:
                claimed_task = self._state.wait_for_task()
                if claimed_task is None:
                    break
                try:
                    error = self._run_task(claimed_task, shared_runtime_kwargs)
                except Exception as exception:
                    error = exception

                if self._state.task_replacement_requested:
                    state = "cancelled"
                elif error:
                    state = "failed"
                else:
                    state = "succeeded"
                self._state.complete_task(state=state, error=error)
        finally:
            cleanup_errors: list[str] = []
            for daemon in reversed(shared_daemons):
                try:
                    daemon.stop()
                except Exception as exception:
                    cleanup_errors.append(str(exception))
            if cleanup_errors:
                logger.warning("shared runtime cleanup failed: %s", "; ".join(cleanup_errors))
