# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""处理排队的用户消息与规划器交互控制，供不同规划后端复用。"""

from __future__ import annotations
import asyncio
from collections.abc import Callable
from harnessvla.dashboard.planner_interaction import DashboardInteractionPort, PlannerSessionDriver
from harnessvla.planner.planner_interface import cancel_and_wait


class PlannerInteractionControl:
    """协调排队输入、中断和任务替换。"""

    def __init__(
        self,
        *,
        interaction: DashboardInteractionPort,
        cancel_active_and_wait: Callable[[], None],
        resume_calls: Callable[[], None],
        emit_user: Callable[[str], None],
        emit_initial_user: Callable[[], None],
        defer_message_ack: bool = False,
        submit_while_busy: bool = False,
        queue_until_complete: bool = False,
    ) -> None:
        self._interaction = interaction
        self._cancel_active_and_wait = cancel_active_and_wait
        self._resume_calls = resume_calls
        self._emit_user = emit_user
        self._emit_initial_user = emit_initial_user
        self._defer_message_ack = defer_message_ack
        self._submit_while_busy = submit_while_busy
        self._queue_until_complete = queue_until_complete
        self._submission_paused = False
        self._lock = asyncio.Lock()
        self._outstanding_completions = 0
        self._interrupting = False

    async def start(self) -> None:
        """后端成功提交首条请求后开放输入。"""
        self._outstanding_completions = 1
        self._interaction.set_planner_activity("busy", accepting_input=not self._interaction.task_replacement_requested)
        self._emit_initial_user()

    async def run(self, driver: PlannerSessionDriver) -> None:
        """交互结束前持续转发排队输入和命令。"""
        version = self._interaction.interaction_version
        while self._interaction.planner_activity != "ended":
            await self._process(driver)
            version = await asyncio.to_thread(self._interaction.wait_for_interaction_change, version)

    async def complete(self, driver: PlannerSessionDriver, *, wait_for_interrupt: bool = False) -> None:
        """记录已完成请求并提交后续排队输入。"""
        if self._interrupting and not wait_for_interrupt:
            self._outstanding_completions = max(0, self._outstanding_completions - 1)
            return
        async with self._lock:
            if self._interaction.planner_activity == "ended":
                return
            self._outstanding_completions = max(0, self._outstanding_completions - 1)
            self._interaction.set_planner_activity("busy" if self._outstanding_completions or self._submission_paused else "idle")
            await self._flush(driver)
            if not self._outstanding_completions and not self._submission_paused:
                continuation = getattr(self._interaction, "continue_exploration", None)
                if continuation is not None:
                    await asyncio.to_thread(continuation)
                    await self._flush(driver)

    def end(self) -> None:
        """结束交互，将未完成消息标记为未发送。"""
        self._interaction.seal_interaction()

    def message_started(self, message_id: str, text: str) -> None:
        """实际开始执行时确认延迟提交的消息。"""
        self._interaction.mark_message_sent(message_id)
        self._emit_user(text)

    def message_discarded(self, message_id: str) -> None:
        """恢复未开始执行的延迟提交。"""
        if self._interaction.planner_activity != "ended":
            self._interaction.mark_message_unsent(message_id)

    async def cancel_active_toolkit(self) -> None:
        """离开事件循环取消工具操作并等待结束。"""
        await cancel_and_wait(self._cancel_active_and_wait)

    async def _interrupt_driver(self, driver: PlannerSessionDriver) -> int:
        # Completion callbacks must drain while _process owns the input lock.
        self._interrupting = True
        try:
            await self.cancel_active_toolkit()
            return await driver.interrupt()
        finally:
            self._interrupting = False

    async def _process(self, driver: PlannerSessionDriver) -> None:
        async with self._lock:
            if self._interaction.planner_activity == "ended":
                return
            if self._interaction.task_replacement_requested:
                try:
                    await self._interrupt_driver(driver)
                except Exception as exception:
                    self._interaction.complete_task_replacement(error=f"planner interrupt failed: {exception_text(exception)}")
                else:
                    self._interaction.complete_task_replacement()
                return
            if self._interaction.claim_interrupt_request():
                try:
                    completed_turn = await self._interrupt_driver(driver)
                    if self._interaction.planner_activity == "ended":
                        return
                    self._resume_calls()
                    self._outstanding_completions = max(0, self._outstanding_completions - completed_turn)
                except Exception as exception:
                    if self._queue_until_complete:
                        self._submission_paused = True
                    self._interaction.complete_interrupt(error=exception_text(exception))
                else:
                    self._submission_paused = False
                    self._interaction.complete_interrupt()
                    self._interaction.set_planner_activity("busy" if self._outstanding_completions else "idle")
                    await self._flush(driver)
                return
            if self._interaction.planner_activity == "idle" or self._submit_while_busy:
                await self._flush(driver)

    async def _flush(self, driver: PlannerSessionDriver) -> None:
        if self._queue_until_complete and (self._outstanding_completions or self._submission_paused):
            return
        message = self._interaction.claim_next_pending_message()
        while message is not None and not self._interaction.task_replacement_requested:
            try:
                added_completions = await driver.submit(message)
            except Exception as exception:
                self._interaction.mark_message_failed(message.message_id, exception_text(exception))
            else:
                if not self._defer_message_ack:
                    self.message_started(message.message_id, message.text)
                self._outstanding_completions += added_completions
                self._interaction.set_planner_activity("busy")
                if self._queue_until_complete and added_completions:
                    return
            message = self._interaction.claim_next_pending_message()


def exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
