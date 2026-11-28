# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""动作序列的确认进度与停止原因；不发送动作，也不重试 RPC。"""

from dataclasses import dataclass
from environments.simulation.robodojo.robot_connection_and_control.read_environment_state import public_episode_budget
from environments.simulation.robodojo.robot_connection_and_control.robot_command_client import ActionRejected, ExecutionSyncError
from harnessvla.tools.schedule_planner_tools import ToolCancelled


@dataclass
class ActionSequenceProgress:
    """只累计环境确认的动作数，单独标记可能已在远端执行的动作。"""

    requested_action_count: int
    episode_status: dict
    episode_ended: bool
    executed_action_count: int = 0
    stop_reason: str | None = None
    error: str | None = None
    execution_uncertain: bool = False

    @property
    def cannot_continue(self) -> bool:
        """原生回合结束、成功或预算耗尽时，不再发送动作。"""
        return self.episode_ended or self.episode_status.get("success") is True or self.episode_status["step"] >= self.episode_status["step_limit"]

    def record_feedback(self, feedback: dict) -> None:
        """终止反馈可以确认零个动作，不能把它误报为执行失败。"""
        action_count = int(feedback["executed_actions"])
        self.executed_action_count += action_count
        self.episode_status = feedback["episode_status"]
        self.episode_ended = feedback["terminated"] or feedback["truncated"]
        if not self.episode_ended and action_count != 1:
            self.stop_reason = "runtime_failure"
            self.error = "Native action was not executed"

    def record_failure(self, exception: Exception) -> None:
        """同步失败仍可携带已确认的反馈；其他通信异常不代表动作未执行。"""
        self.error = str(exception)
        if isinstance(exception, ToolCancelled):
            self.stop_reason = "cancelled"
        elif isinstance(exception, ActionRejected):
            self.stop_reason = "rejected"
        elif isinstance(exception, ExecutionSyncError):
            if exception.feedback is not None:
                self.record_feedback(exception.feedback)
            self.execution_uncertain = exception.execution_uncertain
            self.stop_reason = "execution_unknown" if self.execution_uncertain else "synchronization_lost"
            self.error = str(exception)
        else:
            # 远端可能已经执行，调用者必须重新同步，不能自动重发。
            self.stop_reason = "execution_unknown"
            self.execution_uncertain = True

    def _resolved_stop_reason(self) -> str:
        if self.stop_reason is not None:
            return self.stop_reason
        if self.episode_status.get("success") is True:
            return "native_success"
        if self.episode_status["step"] >= self.episode_status["step_limit"]:
            return "budget_exhausted"
        if self.episode_ended:
            return "episode_end"
        return "completed"

    def as_tool_data(self) -> dict:
        """保留工具协议字段；completed 表示命令完成，不代表任务成功。"""
        stop_reason = self._resolved_stop_reason()
        public_status = public_episode_budget(self.episode_status)
        if "success" in self.episode_status:
            public_status["success"] = self.episode_status["success"]
        execution_succeeded = self.error is None and stop_reason != "runtime_failure"
        result = {
            "success": execution_succeeded,
            "completed": (self.executed_action_count == self.requested_action_count and execution_succeeded),
            "requested_steps": self.requested_action_count,
            "executed_steps": self.executed_action_count,
            "requested_actions": self.requested_action_count,
            "executed_actions": self.executed_action_count,
            "stop_reason": stop_reason,
            "episode_status": public_status,
            "episode_ended": self.cannot_continue,
        }
        if self.error:
            result.update(error=self.error, execution_uncertain=self.execution_uncertain)
        if stop_reason == "cancelled":
            result.update(code="tool_cancelled", interrupted=True)
        return result
