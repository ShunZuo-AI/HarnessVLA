# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将双臂控制器的配置字段与 RLinf 声明逐项核对。"""

from __future__ import annotations
import dataclasses

# 独立列出 HarnessVLA 构造的配置字段，用于检测与 RLinf 接口的偏差。
expected_env_override_fields = {"max_num_steps", "task_description", "joint_reset_qpos", "target_ee_pose", "ee_pose_limit_min", "ee_pose_limit_max"}

expected_hardware_fields = {
    "left_robot_ip",
    "right_robot_ip",
    "base_camera_serials",
    "base_camera_type",
    "left_camera_serials",
    "left_camera_type",
    "right_camera_serials",
    "right_camera_type",
    "left_gripper_type",
    "right_gripper_type",
    "left_gripper_connection",
    "right_gripper_connection",
    "realtime_config",
    "left_controller_node_rank",
    "right_controller_node_rank",
    "node_rank",
    "compliance",
}


def test_override_keys_are_valid_rlinf_fields(fake_rlinf_realworld_modules):
    from harnessvla.robot_runtime import DualFrankaTCPEnvConfig

    valid = {field.name for field in dataclasses.fields(DualFrankaTCPEnvConfig)}
    unknown = sorted(expected_env_override_fields - valid)
    assert not unknown, f"override keys not in DualFrankaTCPEnvConfig: {unknown}"


def test_hardware_keys_are_valid_rlinf_fields(fake_rlinf_realworld_modules):
    from harnessvla.robot_runtime import DualFrankaConfig

    valid = {field.name for field in dataclasses.fields(DualFrankaConfig)}
    unknown = sorted(expected_hardware_fields - valid)
    assert not unknown, f"hardware keys not in DualFrankaConfig: {unknown}"


def test_runtime_config_sets_realtime_mode(fake_rlinf_realworld_modules):
    from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import load_runtime_config

    runtime_config = load_runtime_config(None, task_description="test task")
    hardware = runtime_config.rlinf.cluster.node_groups[0].hardware.configs[0]
    assert hardware["realtime_config"] == "ignore"


def test_controller_carries_calibration_mapping_for_ray_worker(fake_rlinf_realworld_modules):
    from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import load_runtime_config
    from environments.real_world.franka.robot_connection_and_control.load_robot_settings import get_perception_calibration_mapping, set_robot_config_path

    runtime_config = load_runtime_config(None, task_description="test task")

    # Ray 工作进程通过机器人配置路径读取手眼标定。
    set_robot_config_path(runtime_config.controller["robot_config_path"])
    try:
        mapping = get_perception_calibration_mapping()
    finally:
        set_robot_config_path(None)

    assert mapping, "robot config must list easy_handeye YAMLs under perception.calibration so the Ray worker can resolve hand-eye calibration"
