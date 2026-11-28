# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""本次任务的用户提示词模板。"""

TASK = """- task_name: {{task_name}}
- instruction: {{instruction}}
- initial_setup: {{setup}}
- success_criteria: {{success_criteria}}"""

CONSTRAINTS = """{{constraints}}"""

BEGIN = """Call describe_dual_franka_setup, then request_scene_reset before acting.
After operator confirmation and a successful reset, inspect the fresh visual evidence
together with both arms' TCP/gripper/joint-health state, and execute the task
conservatively with the exposed bounded tools. Auxiliary camera views are
artifact views for targeted follow-up inspection only."""
