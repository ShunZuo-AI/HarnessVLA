# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义规划器、工具和运行服务发送给网页的事件及事件接收接口。"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

if TYPE_CHECKING:
    from harnessvla.session import EnvState, StepRecord


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    """追加已有前端对话记录。"""

    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class UsageEvent:
    """更新累计规划用量计数。"""

    inp: int
    out: int
    tool_calls: int


@dataclass(frozen=True, slots=True)
class RuntimeStatusEvent:
    """更新机器人侧运行组件状态。"""

    component: str
    status: str
    error: BaseException | str | None = None


@dataclass(frozen=True, slots=True)
class StepRecordEvent:
    """发布机器人步骤及对应环境状态。"""

    record: StepRecord
    env_state: EnvState


@dataclass(frozen=True, slots=True)
class RunStartedEvent:
    """标记启动完成并开始代理运行。"""


DashboardEvent: TypeAlias = TranscriptEvent | UsageEvent | RuntimeStatusEvent | StepRecordEvent | RunStartedEvent


class DashboardEventSink(Protocol):
    """为规划器、工具集和机器人接收事件。"""

    @property
    def enabled(self) -> bool:
        """判断是否需要生成 Dashboard 专用视图和产物。"""
        ...

    def emit(self, event: DashboardEvent) -> None:
        """处理单个 Dashboard 事件。"""
        ...


@dataclass(frozen=True, slots=True)
class NullDashboardEventSink:
    """Dashboard 禁用时丢弃事件。"""

    @property
    def enabled(self) -> Literal[False]:
        return False

    def emit(self, event: DashboardEvent) -> None:
        return None
