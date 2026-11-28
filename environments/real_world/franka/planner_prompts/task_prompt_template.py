# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""本次任务的用户提示词模板。"""

TASK = """- task_name: {{task_name}}
- instruction: {{instruction}}
- success_criteria: {{success_criteria}}"""

CONSTRAINTS = """{{constraints}}"""

BEGIN = """Call view_env_state with step 0, inspect both camera views and the TCP
state, then execute the task conservatively."""
