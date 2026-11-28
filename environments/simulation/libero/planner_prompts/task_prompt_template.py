# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""本次任务的用户提示词模板。"""

from __future__ import annotations

CELL = """- suite:      {{suite}}
- task:       {{task}}
- seed:       {{seed}}
- output_dir: {{output_dir}}
- audit:      {{output_dir}}/{{recipe_tag}}.json
- recipe:     {{output_dir}}/{{recipe_tag}}_recipe.jsonl"""


MODE = """Inspect `agentview_high.png` returned by `view_env_state`, then use
`back_project` or `segment` to localize objects before motion."""

GEOMETRY_MODE = """Identify the target in the recorded agentview image. Use accepted
`geometry` measurements for motion and localize missing quantities with
`back_project` or `segment`."""


BEGIN = """Read the guides, then call `view_env_state({"step": 0})` and inspect
`task_language` and `agentview_high.png`. Read matching memory and available
seed-0 references for the current task and scene, then localize, plan, and execute."""

WAM_MEMORY = "Local memory directory: {{memory_dir}}."

WAM_BEGIN = "Call view_env_state at step 0, inspect the task and camera images, and use wam_act to begin."
