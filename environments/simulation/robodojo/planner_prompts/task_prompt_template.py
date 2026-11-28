# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义本次任务名、布局、模型控制方式等用户提示词模板。"""

from __future__ import annotations

TASK = """- task:   {{task}}
- seed group: {{seed}}
- layout: {{layout}}
- env_cfg: {{env_cfg_type}}
- control: analytic joint targets and {{policy_control}}
- output_dir: {{output_dir}}
- scene (static hint): {{task_summary}}"""

BEGIN = """Call `view_env_state` first to read the instruction, observe the scene
and check the native action budget before planning. Localize relevant targets,
act through the registered primitives, inspect execution feedback, and record
the outcome before finishing."""
