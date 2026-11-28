# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""dual_franka 接入，读取本机机器人配置，组合任务参数并适配 RLinf 运行环境。"""

from __future__ import annotations
from pathlib import Path
from typing import Any
from omegaconf import OmegaConf
from environments.real_world.franka.robot_connection_and_control.load_robot_settings import (
    FrankaRuntimeConfig,
    flatten_control,
    load_mapping,
    require_mapping,
    strict_mapping,
)

# Fixed two-node placement (the RLinf cluster/placement is a training concern;
# HarnessVLA only evaluates). Users do not change these.
NODES = [0, 1]
hardware_node = 0
left_controller_node = 0
right_controller_node = 1

# Primitive-control knobs consumed by the HarnessVLA dual-Franka env server. RLinf
# has no equivalent fields; ``max_step_*`` bound each interpolation step.
CONTROL = {
    "move": {"timeout_s": 20.0, "tolerance_m": 0.006, "max_step_m": 0.02},
    "rotate": {"timeout_s": 20.0, "tolerance_rad": 0.04, "max_step_rad": 0.1},
    # 迭代上限留足余量，由超时控制慢速收敛；大位移按插值段数增加预算。
    "servo": {"iteration_multiplier": 50, "min_iterations": 200},
    "gripper": {"settle_s": 1.5, "timeout_s": 10.0, "max_iterations": 4},
}

RECOVERY = {"return_timeout_s": 20.0, "return_tolerance_m": 0.006, "return_tolerance_rad": 0.04}

# 禁用 RLinf 自动重置，避免任务中途打开夹爪并将双臂归位。
EPISODE_STEPS = 300

default_config = Path(__file__).with_name("robot_settings.example.yaml")


def camera_slot(observation: dict[str, Any], slot: str) -> tuple[list[str], str]:
    values = observation.get(slot, [])
    if not isinstance(values, list) or not values:
        raise ValueError(f"cameras.observation.{slot} must be a non-empty list")
    serials: list[str] = []
    camera_type: str | None = None
    for index, value in enumerate(values):
        camera = require_mapping(value, f"cameras.observation.{slot}[{index}]")
        serials.append(str(camera["serial"]))
        current_type = str(camera.get("type", "realsense"))
        if camera_type is None:
            camera_type = current_type
        elif current_type != camera_type:
            raise ValueError(f"all cameras in {slot} must use one camera type")
    return serials, camera_type or "realsense"


def _perception_cameras(cameras: dict[str, Any]) -> dict[str, Any]:
    """根据 YAML 标识和默认值构建相机配置。"""
    perception = require_mapping(cameras.get("perception", {}), "cameras.perception")
    output: dict[str, Any] = {}
    for name, value in perception.items():
        camera = require_mapping(value, f"cameras.perception.{name}")
        output[str(name)] = {"serial_number": str(camera["serial"]), "camera_type": str(camera.get("type", "realsense")), "enable_depth": True}
    return {"cameras": output}


def parse_agent_observation(cameras: dict[str, Any]) -> dict[str, list[str]]:
    """从机器人配置读取相机展示策略。"""
    default = {"inline_cameras": ["d455"], "auxiliary_cameras": ["left_wrist", "base", "right_wrist"]}
    agent_observation = cameras.get("agent_observation", default)
    policy = require_mapping(agent_observation, "cameras.agent_observation")
    out: dict[str, list[str]] = {}
    for key in ("inline_cameras", "auxiliary_cameras"):
        value = policy.get(key, default[key])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"cameras.agent_observation.{key} must be a list of strings")
        out[key] = [str(item) for item in value]
    return out


def _projection_views(raw: dict[str, Any]) -> dict[str, Any]:
    perception = require_mapping(raw.get("perception"), "perception")
    views = require_mapping(perception.get("projection_views"), "perception.projection_views")
    return {str(alias): dict(require_mapping(value, f"perception.projection_views.{alias}")) for alias, value in views.items()}


def _joint_health_thresholds(raw: dict[str, Any]) -> dict[str, dict[str, float]]:
    """从用户配置读取各机械臂关节健康阈值。"""
    joint_health = require_mapping(raw.get("joint_health"), "joint_health")
    thresholds = require_mapping(joint_health.get("thresholds"), "joint_health.thresholds")
    out: dict[str, dict[str, float]] = {}
    for arm in ("left", "right"):
        values = require_mapping(thresholds.get(arm), f"joint_health.thresholds.{arm}")
        out[arm] = {str(key): float(value) for key, value in values.items()}
    return out


def load_runtime_config(path: str | Path | None, *, task_description: str) -> FrankaRuntimeConfig:
    """加载用户 YAML、合并开发默认值并创建适配器。"""
    # Lazy RLinf imports: keys are validated against these dataclasses (drift
    # guard), deferred so importing this module stays RLinf-free.
    from harnessvla.robot_runtime import DualFrankaConfig, DualFrankaTCPEnvConfig

    raw = load_mapping(path or default_config)
    robot = require_mapping(raw.get("robot"), "robot")
    arms = require_mapping(robot.get("arms"), "robot.arms")
    left = require_mapping(arms.get("left"), "robot.arms.left")
    right = require_mapping(arms.get("right"), "robot.arms.right")
    left_gripper = require_mapping(left.get("gripper"), "robot.arms.left.gripper")
    right_gripper = require_mapping(right.get("gripper"), "robot.arms.right.gripper")
    cameras = require_mapping(raw.get("cameras"), "cameras")
    observation = require_mapping(cameras.get("observation"), "cameras.observation")
    workspace = require_mapping(raw.get("workspace"), "workspace")
    joint_health_thresholds = _joint_health_thresholds(raw)

    base_serials, base_type = camera_slot(observation, "base")
    left_serials, left_type = camera_slot(observation, "left_wrist")
    right_serials, right_type = camera_slot(observation, "right_wrist")

    hardware = strict_mapping(
        DualFrankaConfig,
        {
            "left_robot_ip": str(left["ip"]),
            "right_robot_ip": str(right["ip"]),
            "base_camera_serials": base_serials,
            "base_camera_type": base_type,
            "left_camera_serials": left_serials,
            "left_camera_type": left_type,
            "right_camera_serials": right_serials,
            "right_camera_type": right_type,
            "left_gripper_type": str(left_gripper["type"]),
            "right_gripper_type": str(right_gripper["type"]),
            "left_gripper_connection": left_gripper.get("connection"),
            "right_gripper_connection": right_gripper.get("connection"),
            "realtime_config": robot.get("realtime_config"),
            "compliance": robot.get("compliance"),
            "left_controller_node_rank": left_controller_node,
            "right_controller_node_rank": right_controller_node,
            "node_rank": hardware_node,
        },
        where="cluster.node_groups[].hardware.configs[]",
    )
    override_cfg = strict_mapping(
        DualFrankaTCPEnvConfig,
        {
            "max_num_steps": EPISODE_STEPS,
            "task_description": task_description,
            "joint_reset_qpos": list(workspace["joint_reset_qpos"]),
            "target_ee_pose": list(workspace["target_ee_pose"]),
            "ee_pose_limit_min": list(workspace["ee_pose_limit_min"]),
            "ee_pose_limit_max": list(workspace["ee_pose_limit_max"]),
        },
        where="env.eval.override_cfg",
    )

    rlinf = OmegaConf.create({
        "cluster": {
            "num_nodes": max(NODES) + 1,
            "component_placement": {"env": {"node_group": "dual_franka", "placement": 0}},
            "node_groups": [
                {"label": "dual_franka", "node_ranks": ",".join(str(node) for node in NODES), "hardware": {"type": "DualFranka", "configs": [hardware]}}
            ],
        },
        "env": {
            "eval": {
                "seed": 0,
                "group_size": 1,
                "auto_reset": False,
                "ignore_terminations": False,
                "use_fixed_reset_state_ids": False,
                "max_episode_steps": None,
                "use_spacemouse": False,
                "use_gello": False,
                "use_gello_joint": False,
                "no_gripper": False,
                "main_image_key": str(cameras["main"]),
                "keyboard_reward_wrapper": None,
                "use_relative_frame": False,
                "video_cfg": {},
                "init_params": {"id": "HarnessVLADualFrankaTCPEnv-v1"},
                "override_cfg": override_cfg,
            }
        },
    })
    controller = flatten_control(CONTROL)
    rotation_hold = require_mapping(raw.get("rotation_hold", {}), "rotation_hold")
    # max_drift_m must be finite and > 0 (m); exceeding it aborts rotation.
    max_drift = float(rotation_hold.get("max_drift_m", 0.10))
    controller["rotate_max_drift_m"] = max_drift
    controller["robot_config_path"] = str(Path(path or default_config).expanduser().resolve())
    controller["perception"] = _perception_cameras(cameras)
    controller["agent_observation"] = parse_agent_observation(cameras)
    controller["projection_views"] = _projection_views(raw)
    controller["recovery_return_timeout_s"] = RECOVERY["return_timeout_s"]
    controller["recovery_return_tolerance_m"] = RECOVERY["return_tolerance_m"]
    controller["recovery_return_tolerance_rad"] = RECOVERY["return_tolerance_rad"]
    controller["joint_health_thresholds"] = joint_health_thresholds
    return FrankaRuntimeConfig(rlinf=rlinf, controller=controller)
