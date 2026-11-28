# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""efe 接入，组装此机器人供 Agent 使用的工具，并接入统一状态记录。"""

from __future__ import annotations
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from environments.simulation.efe.planner_tools import arm_actions_and_observations as efe_tools
from environments.simulation.efe.planner_tools.arm_actions_and_observations import EfeTools, view_env_state
from environments.simulation.efe.planner_tools.execute_robot_skills import EfeSkills
from environments.simulation.efe.robot_connection_and_control.robot_command_client import EfeEnvClient
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.session import EnvState
from harnessvla.tools import Toolkit, ToolResult, iter_tools, tool
from harnessvla.utils.run_logging import get_logger

if TYPE_CHECKING:
    from harnessvla.memory.task_memory_manager import MemoryManager

logger = get_logger("efe")

# The shared tools describe robot artifacts. EFE sessions work on one live
# episode, so their descriptions must not point the model at recipes or audits.
efe_tool_descriptions = {
    "read_text_file": (
        "Read a UTF-8 text file. Use for the task instruction, HarnessVLA memory "
        "files, and run artifacts. Large files are truncated.\n\n"
        "Args:\n"
        "    path: Absolute or workspace-relative path\n"
        "    max_chars: Max chars (default 40000)"
    ),
    "write_text_file": (
        "Write a UTF-8 text file (creates parent dirs). A relative path "
        "resolves against the workspace. Write notes that must survive the "
        "trial under {{output_dir}}; files elsewhere in the task container do "
        "not leave it."
    ),
    "list_dir": (
        "List files in a directory (non-recursive). Default = the run output "
        "directory. Use to inspect the workspace or memory corpus.\n\n"
        "Args:\n"
        "    path: Default: the run output directory"
    ),
}


def tool_capabilities(client: EfeEnvClient, *, enable_skills: bool = True) -> dict[str, bool]:
    """根据当前任务实际工具能力生成提示词标记。"""
    return {
        "skills": enable_skills and EfeSkills.unavailable_reason(client.spec) is None,
        "reset": client.reset_budget > 0,
        "end_episode": client.success_hidden,
    }


class EfeToolkit(Toolkit):
    """向规划器公开 EFE 原始工具和高层技能。"""

    def __init__(
        self, *, client: EfeEnvClient, dashboard_events: DashboardEventSink, memory: MemoryManager, state_output_dir: Path | str, enable_skills: bool = True
    ) -> None:
        self._client = client
        self._solved = False
        self._call_counts: Counter[str] = Counter()
        self._failed_counts: Counter[str] = Counter()
        self._start_submits = client.submit_calls
        self._start_steps = client.control_steps
        self._start_observes = client.observe_calls
        state = EnvState(state_output_dir)
        super().__init__(dashboard_events=dashboard_events, state=state, memory=memory)
        self._service = EfeTools(client=client, state=state)
        self._skills_error: str | None = None
        self._skills: EfeSkills | None = None
        if enable_skills:
            reason = EfeSkills.unavailable_reason(client.spec)
            if reason is None:
                self._skills = EfeSkills(client=client, check_cancelled=self.raise_if_cancelled)
            else:
                # Keep the raw tools and record why no action skill is registered.
                self._skills_error = reason
                logger.warning("EFE skills unavailable: %s", reason)
        for declaration in iter_tools(self._service):
            if declaration.name == "efe_submit" and self._skills is not None:
                continue
            if declaration.name == "efe_reset" and client.reset_budget <= 0:
                continue
            if declaration.name == "efe_end_episode" and not client.success_hidden:
                continue
            self.add_tool(declaration)
        self.add_tool(view_env_state.with_handler(partial(view_env_state, state=state)))
        if self._skills is not None:
            self.add_tools(iter_tools(self._skills))
        self.add_tool(self.finish, replace=True)

    def _register_common_tools(self) -> None:
        super()._register_common_tools()
        for declaration in list(self._tools.values()):
            description = efe_tool_descriptions.get(declaration.name)
            if description is not None:
                self.add_tool(replace(declaration, description=description), replace=True)

    @property
    def skills_enabled(self) -> bool:
        """判断当前任务是否注册高层技能。"""
        return self._skills is not None

    @tool(name="finish", readonly=True)
    def finish(self, status: Literal["completed", "stuck"], summary: str) -> ToolResult:
        """End the session after saving artifacts and notes; no further tools run.
        The verifier determines success independently.

        Args:
            status: Whether the agent finished its work or cannot continue.
            summary: What was achieved and what remains uncertain.
        """
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """统计工具调用数和失败数。"""
        tool_result = super().execute_tool(name, input_dict)
        self._call_counts[name] += 1
        if tool_result.is_error:
            self._failed_counts[name] += 1
        return tool_result

    def get_env_state(self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float) -> ToolResult:
        """状态改变后记录公开本体状态。"""
        record = efe_tools.dump_state(
            self._client,
            self.state,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            frames=self._service.latest_frames(),
            camera_geometry=self._service.latest_camera_geometry(),
        )
        out = ToolResult(data=record.to_blob())
        out.data["agent_elapsed_s"] = elapsed_s
        if result.get("interrupted"):
            out.data.update(result)
        return out

    def solved(self) -> bool:
        """读取服务原生成功判定，不将 finish 视为评分。"""
        self._solved |= self._client.done and self._client.done_reason == "success"
        return self._solved

    def metrics(self) -> dict[str, Any]:
        """返回当前会话用于对比的计数。"""
        skill_calls = sum(count for name, count in self._call_counts.items() if name in EfeSkills.skill_names)
        return {
            "tool_calls": sum(self._call_counts.values()),
            "failed_calls": sum(self._failed_counts.values()),
            "skill_calls": skill_calls,
            "efe_submit_calls": self._client.submit_calls - self._start_submits,
            "efe_control_steps": self._client.control_steps - self._start_steps,
            "efe_observe_calls": self._client.observe_calls - self._start_observes,
            "skills_enabled": self._skills is not None,
            "skills_error": self._skills_error,
        }

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """为运行收尾收集服务和工具计数。"""
        del success  # The verifier owns task scoring.
        return {
            **self.metrics(),
            "service": {
                "protocol": self._client.spec.get("protocol"),
                "robot": self._client.spec.get("robot"),
                "action_types": sorted(self._client.spec["action_types"]),
            },
            "done": self._client.done,
            "done_reason": self._client.done_reason,
        }
