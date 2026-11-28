# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义不同机器人共用的提示词片段。"""

from __future__ import annotations
from harnessvla.planner_prompts.format_prompt_sections import BulletList

OUTPUT = BulletList([
    "Brief reasoning before each tool call (1-2 sentences): observation -> decision.",
    "Don't re-read files already in this session. Don't view_env_state right after a primitive tool already returned the state.",
    "Numerical coords in 3 decimals are enough.",
    "Save artifacts BEFORE calling finish. Stop immediately after writing the audit; do not chat further.",
])

USER = {
    "Task": """
    - suite:   {{suite}}
    - task:    {{task}}
    - seed:    {{seed}}
    - output_dir: {{output_dir}}
    - output:  {{output_dir}}/
      - audit filename:  {{recipe_tag}}.json
    """
}
