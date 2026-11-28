# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义网页消息、交互端口和规划会话驱动接口。"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Protocol

PlannerActivity = Literal["starting", "idle", "busy", "ended"]
DashboardMessageStatus = Literal["pending", "sending", "sent", "withdrawn", "failed", "unsent"]


@dataclass(slots=True)
class DashboardMessage:
    """保存通过 Dashboard 提交的用户消息。"""

    message_id: str
    text: str
    status: DashboardMessageStatus
    error: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        """返回供前端使用的 JSON 安全数据。"""
        return {"message_id": self.message_id, "text": self.text, "status": self.status, "error": self.error}


class PlannerSessionDriver(Protocol):
    """定义交互控制器使用的规划后端操作。"""

    async def submit(self, message: DashboardMessage) -> int:
        """提交输入并返回预计新增的完成事件数。"""
        ...

    async def interrupt(self) -> int:
        """请求中断，返回应从等待计数中移除的完成数。"""
        ...


class DashboardInteractionPort(Protocol):
    """向规划器提供 Dashboard 会话交互接口。"""

    @property
    def planner_activity(self) -> PlannerActivity:
        """返回当前规划器的输入活动状态。"""
        ...

    @property
    def interaction_version(self) -> int:
        """返回单调递增的交互状态版本。"""
        ...

    def wait_for_interaction_change(self, since: int, timeout: float | None = None) -> int:
        """等待交互变化并返回最新版本。"""
        ...

    def claim_next_pending_message(self) -> DashboardMessage | None:
        """无任务替换请求时领取下一条待处理消息。"""
        ...

    def mark_message_sent(self, message_id: str) -> DashboardMessage:
        """确认消息已成功提交。"""
        ...

    def mark_message_failed(self, message_id: str, error: str) -> DashboardMessage:
        """记录消息提交失败。"""
        ...

    def mark_message_unsent(self, message_id: str) -> DashboardMessage:
        """恢复未开始执行的队列提交。"""
        ...

    def claim_interrupt_request(self) -> bool:
        """领取排队的中断请求。"""
        ...

    def complete_interrupt(self, error: str | None = None) -> None:
        """完成已领取的中断请求。"""
        ...

    def set_planner_activity(self, activity: PlannerActivity, *, accepting_input: bool | None = None) -> None:
        """更新规划活动状态及输入接收状态。"""
        ...

    def seal_interaction(self) -> None:
        """结束当前交互会话。"""
        ...

    @property
    def task_replacement_requested(self) -> bool:
        """判断当前任务是否需要让位于新任务。"""
        ...

    def complete_task_replacement(self, error: str | None = None) -> None:
        """到达安全边界后关闭旧对话。"""
        ...


class DashboardInteractionError(RuntimeError):
    """表示无效 Dashboard 交互操作的基础异常。"""


class InteractionUnavailableError(DashboardInteractionError):
    """表示当前会话不接收 Dashboard 输入。"""


class UnknownDashboardMessageError(DashboardInteractionError):
    """表示请求消息不属于当前会话。"""


class DashboardMessageConflictError(DashboardInteractionError):
    """表示消息不能执行指定状态转换。"""
