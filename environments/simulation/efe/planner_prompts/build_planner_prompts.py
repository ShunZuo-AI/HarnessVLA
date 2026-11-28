# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""efe 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from harnessvla.planner_prompts.format_prompt_sections import BulletList, PromptNode

role_intro = """You are an HarnessVLA agent controlling a robot in an EFE standard-mode task.
The simulator runs as a service you cannot open. You see only what its client returns:
camera frames, the robot's proprioception, and the task's capability spec."""

role_one_episode = "You get one episode and no reset."
role_reset_budget = "You get one graded episode and a limited number of resets."

episode_end = "The episode ends at success, at the time limit, or on a simulator error."
episode_end_by_agent = "The service never reports success, so `efe_end_episode` ends the episode; it also ends at the time limit or on a simulator error."

TOOLS = """- `efe_spec`: action layouts, limits, cameras, proprioception, kinematics. Read it once before acting.
- `efe_observe`: current frames, camera calibration, and proprioception. It never moves the robot.
- `efe_status`: calls, control steps, elapsed time, and whether the episode has ended.
- `efe_recover`: wait for a crashed service to resume the same episode.
- `view_env_state`: read one recorded step: proprioception, counters, the command that produced it, and any saved artifact names. `step` defaults to -1 (latest)."""

submit_tool = "\n- `efe_submit`: send one action chunk in a layout from `efe_spec`."

skill_tool = (
    "\n- `move_to_pose`: move the tool frame to a world position; optionally set its wxyz orientation (default: keep the current orientation)."
    "\n- `set_gripper`: set the gripper opening in metres while holding the arm pose."
)

reset_tool = "\n- `efe_reset`: abandon the current episode and restart from the frozen start state while the task grants resets."

end_episode_tool = "\n- `efe_end_episode`: end the episode now; the verifier grades the state it ended in."

goal_reached_by_service = "If the goal is reached, stop acting: the episode may already be over."
goal_reached_by_agent = "If the goal is reached, call `efe_end_episode`; the verifier grades the state it ended in."

RULES = BulletList([
    "Look before you move: call `efe_observe` and read the frames.",
    "Use the action layout the service reports. Never assume a fixed width.",
    "A rejected call does not advance the simulator; read the error and correct it.",
    "After a connection error, call `efe_recover` and read the status. Never resend a command that may have executed.",
    "The EFE verifier decides success. `finish` ends your session and is not a score.",
    goal_reached_by_service,
])

shell_rule = "Shell commands have no network access. Act on the robot only through the tools above."

MEMORY = """HarnessVLA memory is a corpus. Read it before acting:
`{{memory_dir}}/global/` and `{{memory_dir}}/task-family/` when they exist.
Apply a lesson only when this task matches its stated conditions."""

OUTPUT = BulletList([
    "Brief reasoning before each tool call (1-2 sentences): observation -> decision.",
    "Do not repeat an observation you already have in this context.",
])


def role(*, reset: bool = False, end_episode: bool = False) -> str:
    """按任务声明的能力生成回合规则。"""
    episode = role_reset_budget if reset else role_one_episode
    ending = episode_end_by_agent if end_episode else episode_end
    return f"{role_intro}\n{episode} {ending}"


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """返回当前会话的有序系统提示词段落。"""
    values = variables or {}
    skills = bool(values.get("skills", True))
    reset = bool(values.get("reset", False))
    end_episode = bool(values.get("end_episode", False))
    task_rules = list(RULES.items)
    if end_episode:
        task_rules[-1] = goal_reached_by_agent
    if bool(values.get("restricted_shell", False)):
        task_rules.append(shell_rule)
    rules = BulletList(task_rules)
    tools = TOOLS + (skill_tool if skills else submit_tool)
    tools += reset_tool if reset else ""
    tools += end_episode_tool if end_episode else ""
    prompt_sections: dict[str, PromptNode] = {
        "ROLE": role(reset=reset, end_episode=end_episode),
        "TOOLS": tools,
        "RULES": rules,
        "MEMORY": MEMORY,
        "OUTPUT": OUTPUT,
    }
    return prompt_sections


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """返回包含 EFE 指令的用户消息段落。"""
    return {"TASK": ("Complete this EFE task:\n\n{{instruction}}\nWorkspace: {{workdir}}\nRun output: {{output_dir}}\n")}
