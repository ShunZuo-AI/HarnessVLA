# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证提示词中的任务经验。

Tests for the curated RoboTwin prompt."""

from __future__ import annotations
import pytest
from environments.simulation.robotwin.planner_prompts.build_planner_prompts import system_prompt, user_prompt
from harnessvla.planner_prompts.format_prompt_sections import format_prompt


def test_prompts_render_with_memory_relative_paths():
    prompt_fields = {
        "task_name": "beat_block_hammer",
        "task_config": "demo_randomized",
        "seed": 100000,
        "memory_dir": "memory/robotwin",
        "reference_tag": "robotwin_beat_block_hammer_demo_randomized_s0",
    }

    system = format_prompt(system_prompt(), variables=prompt_fields)
    user = format_prompt(user_prompt(), variables=prompt_fields)

    assert "environments/simulation/robotwin/guides/GUIDE_HARNESSVLA.md" in system
    assert "memory/robotwin/task-specific/robotwin_beat_block_hammer_demo_randomized_s0.json" in system
    assert "memory/robotwin/task-specific/robotwin_beat_block_hammer_demo_randomized_s0_recipe.jsonl" in system
    assert "memory/robotwin/MEMORY.md" in system
    assert "task: beat_block_hammer" in user
    assert "seed: 100000" in user
    assert "task_config: demo_randomized" in user
    assert "{{" not in system + user


@pytest.mark.parametrize("mode", ["eval", "explore"])
def test_uniwam_prompt_selects_wam_tool_and_memory_for_mode(mode):
    prompt_fields = {
        "policy_backend": "uniwam",
        "policy_kind": "wam",
        "mode": mode,
        "memory_dir": "shared-memory",
        "task_name": "beat_block_hammer",
        "task_config": "demo_randomized",
        "seed": 7,
        "reference_tag": "beat_block_hammer_s0",
        "recipe_tag": "test",
        "session_number": 1,
        "session_max": 3,
        "memory_inbox": "shared-memory/inbox",
        "explore_attempts_per_session": 5,
        "output_dir": "output",
    }
    system = format_prompt(system_prompt(prompt_fields), variables=prompt_fields)
    user = format_prompt(user_prompt(prompt_fields), variables=prompt_fields)
    assert "GUIDE_HARNESSVLA.md" in system
    assert "{{" not in system + user
    assert "wam_act" in system + user
    assert "lingbot_act" not in system + user
    if mode == "eval":
        assert "shared-memory/MEMORY.md" in system
    else:
        assert "shared-memory/inbox/wip/" in system
