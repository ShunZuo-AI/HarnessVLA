# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""本次任务的用户提示词模板。"""

CELL = """- task: {{task_name}}
- seed: {{seed}}
- task_config: {{task_config}}
"""

BEGIN = """Follow the required read order, bind the current task's targets and
relations from fresh observation, then execute the first unmet recipe phase.
After each action verify its observable gate, preserve achieved relations, and
use the complete current task_language unchanged for every call to the action model."""

WAM_TASK = "Inspect view_env_state for the native task and current scene, then use wam_act."

WAM_MEMORY = "Local memory directory: {{memory_dir}}."
