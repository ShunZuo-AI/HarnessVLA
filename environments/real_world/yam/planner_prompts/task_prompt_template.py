# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""本次任务的用户提示词模板。"""

CELL = """- task: {{task_id}}
- seed label: {{seed}}
- instruction: {{instruction}}
"""

BEGIN = """Follow the required read order, bind the current target and relation
from fresh YAM observations, then execute the first unmet phase. Use the complete
task language as the overall goal.
Verify env eval_success before finish."""
