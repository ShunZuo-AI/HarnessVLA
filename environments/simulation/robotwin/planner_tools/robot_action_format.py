# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，定义该环境原生关节或末端动作的字段布局和约定。"""

from harnessvla.robots.components.am_contracts import AMControlSpec

# Maximum number of executed controller targets retained by the environment client.
qpos_history_capacity = 16

# Native joint_action.vector order: left six joint targets and gripper,
# then right six joint targets and gripper. Preserve native gripper values.
robotwin_qpos = AMControlSpec(
    embodiment="robotwin_qpos14", action_space="robotwin.joint_action.qpos14.v1", action_schema=[f"joint_action_{i}" for i in range(14)], action_type="qpos"
)

# Absolute native end-effector poses with wxyz quaternions, left arm first.
robotwin_eef = AMControlSpec(
    embodiment="robotwin_eef16",
    action_space="robotwin.eef_pose.absolute.v1",
    action_schema=[f"{arm}_{field}" for arm in ("left", "right") for field in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")],
    action_type="ee",
)

robotwin_controllers = {spec["action_space"]: spec for spec in (robotwin_qpos, robotwin_eef)}
