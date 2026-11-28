# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证任务提示词的组合和变量替换。

EFE prompt composition contracts."""

from __future__ import annotations
from environments.simulation.efe.planner_prompts.build_planner_prompts import system_prompt
from harnessvla.planner_prompts.format_prompt_sections import format_prompt

_VARIABLES = {"memory_dir": "/memory"}


def _render(**flags) -> str:
    variables = {**_VARIABLES, **flags}
    return format_prompt(system_prompt(variables), variables=variables)


def test_prompt_guidance_matches_the_run_configuration():
    default = _render()
    restricted = _render(restricted_shell=True)

    assert "move_to_pose" in default
    assert "move_to_pose" not in _render(skills=False)
    assert "no network access" not in default
    assert "no network access" in restricted


def test_skill_guidance_follows_the_run_variables():
    variables = {**_VARIABLES, "skills": False}

    text = format_prompt(system_prompt(variables), variables=variables)

    assert "move_to_pose" not in text


def test_capabilities_follow_the_run_variables_for_the_generic_entry():
    variables = {**_VARIABLES, "skills": False, "reset": True, "end_episode": True}

    rendered_prompt = format_prompt(system_prompt(variables), variables=variables)

    assert "efe_submit" in rendered_prompt
    assert "move_to_pose" not in rendered_prompt
    assert "efe_reset" in rendered_prompt
    assert "efe_end_episode" in rendered_prompt
    assert "no reset" not in rendered_prompt
    assert "ends at success" not in rendered_prompt


def test_episode_controls_follow_the_task_capabilities():
    assert "efe_reset" not in _render()
    assert "efe_end_episode" not in _render()

    text = _render(reset=True, end_episode=True)

    assert "efe_reset" in text
    assert "efe_end_episode" in text


def test_role_does_not_deny_a_reset_the_task_grants():
    text = _render(reset=True)

    assert "no reset" not in text
    assert "efe_reset" in text


def test_role_does_not_promise_a_success_signal_the_service_hides():
    text = _render(end_episode=True)

    assert "ends at success" not in text
    assert "efe_end_episode" in text


def test_role_keeps_the_single_episode_statement_when_nothing_is_granted():
    text = _render()

    assert "no reset" in text
    assert "ends at success" in text


def test_role_states_both_capabilities_together():
    text = _render(reset=True, end_episode=True)

    assert "no reset" not in text
    assert "ends at success" not in text
    assert "limited number of resets" in text


def test_recorded_state_tool_is_documented():
    assert "view_env_state" in _render()


def test_hidden_success_tells_the_agent_to_end_the_episode():
    text = _render(end_episode=True)

    assert "may already be over" not in text
    assert "call `efe_end_episode`" in text
