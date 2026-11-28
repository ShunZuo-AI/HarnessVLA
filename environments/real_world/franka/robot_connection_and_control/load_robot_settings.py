# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""franka 接入，读取本机机器人配置，组合任务参数并适配 RLinf 运行环境。"""

from __future__ import annotations
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml
from omegaconf import DictConfig, OmegaConf

default_config = Path(__file__).with_name("robot_settings.example.yaml")

_robot_config_path: Path | None = None


def set_robot_config_path(path: str | Path | None) -> None:
    """记录机器人配置命令行参数，未指定时为 None。"""
    global _robot_config_path
    _robot_config_path = Path(path).expanduser() if path else None


def get_robot_config_path(default: str | Path = default_config) -> Path:
    """返回显式机器人配置路径，否则使用打包默认配置。"""
    return Path(_robot_config_path or default)


def calibration_mapping_from(perception: Any) -> dict[str, str]:
    """返回经校验的感知标定来源映射。"""
    if not isinstance(perception, dict):
        return {}
    mapping = perception.get("calibration")
    if not isinstance(mapping, dict):
        return {}
    invalid = sorted(key for key, value in mapping.items() if not isinstance(value, (str, Path)))
    if invalid:
        raise ValueError(f"perception.calibration values must be easy_handeye YAML paths; got non-path value(s) for {invalid}")
    return {str(key): str(value) for key, value in mapping.items()}


def get_perception_calibration_mapping() -> dict[str, str]:
    """读取机器人配置中的标定 YAML 来源映射。"""
    raw = load_mapping(get_robot_config_path())
    return calibration_mapping_from(raw.get("perception"))


def load_easy_handeye_yaml(path: str | Path) -> dict[str, Any]:
    """加载单个 easy_handeye 标定条目。"""
    yaml_path = Path(path).expanduser()
    if not yaml_path.exists():
        raise ValueError(f"easy_handeye calibration YAML not found: {yaml_path}")
    try:
        data = yaml.safe_load(yaml_path.read_text(errors="replace"))
    except yaml.YAMLError as exception:
        raise ValueError(f"invalid easy_handeye calibration YAML {yaml_path}: {exception}") from exception
    if not isinstance(data, dict) or not isinstance(data.get("parameters"), dict) or not isinstance(data.get("transformation"), dict):
        raise ValueError(f"{yaml_path} must be an easy_handeye calibration YAML (a mapping with 'parameters' and 'transformation' sections)")
    transformation = data["transformation"]
    missing = {"x", "y", "z", "qx", "qy", "qz", "qw"} - set(transformation)
    if missing:
        raise ValueError(f"{yaml_path} missing transform fields: {sorted(missing)}")
    return {"source_name": yaml_path.name, "arm": data.get("arm"), "parameters": data["parameters"], "transformation": dict(transformation)}


def describe_calibration_source() -> str:
    """描述机器人配置中的手眼标定文件映射。"""
    mapping = get_perception_calibration_mapping()
    if not mapping:
        return f"no perception.calibration easy_handeye YAML mapping configured in {get_robot_config_path()}"
    listed = ", ".join(f"{key}={Path(value).expanduser()}" for key, value in sorted(mapping.items()))
    return f"easy_handeye YAMLs (robot-config perception.calibration): {listed}"


def validate_calibration_sources() -> None:
    """配置的标定文件不存在时立即失败。"""
    mapping = get_perception_calibration_mapping()
    missing = [f"{key}: {Path(value).expanduser()}" for key, value in sorted(mapping.items()) if not Path(value).expanduser().exists()]
    if missing:
        raise ValueError(
            f"hand-eye calibration YAML(s) not found: {'; '.join(missing)}. "
            "Run the easy_handeye calibration first (it saves YAMLs under "
            "~/.ros/easy_handeye/ by default) or fix perception.calibration in "
            f"{get_robot_config_path()}"
        )


# Developer defaults

# Primitive-control knobs consumed by the HarnessVLA Franka env server. RLinf has no
# equivalent fields, so these live here rather than in any RLinf dataclass.
CONTROL = {
    "move": {"timeout_s": 15.0, "tolerance_m": 0.005},
    "rotate": {"timeout_s": 15.0, "tolerance_rad": 0.04},
    "servo": {"iteration_multiplier": 4, "min_iterations": 8},
    "gripper": {"settle_s": 0.25, "timeout_s": 8.0, "max_iterations": 4},
}

compliance_param = {
    "translational_stiffness": 2000,
    "translational_damping": 89,
    "rotational_stiffness": 150,
    "rotational_damping": 7,
    "translational_Ki": 0,
    "translational_clip_x": 0.01,
    "translational_clip_y": 0.01,
    "translational_clip_z": 0.01,
    "translational_clip_neg_x": 0.01,
    "translational_clip_neg_y": 0.01,
    "translational_clip_neg_z": 0.01,
    "rotational_clip_x": 0.02,
    "rotational_clip_y": 0.02,
    "rotational_clip_z": 0.02,
    "rotational_clip_neg_x": 0.02,
    "rotational_clip_neg_y": 0.02,
    "rotational_clip_neg_z": 0.02,
    "rotational_Ki": 0,
}

# 这里只覆盖列出的 RLinf 字段，其余保留默认值。
env_defaults = {
    # HarnessVLA drives the cameras through its own env server; it does not run the
    # in-process camera player.
    "enable_camera_player": False,
    # The back-projection primitives need per-pixel depth.
    "enable_camera_depth": True,
    # Episodes are bounded by the planner, not a step budget.
    "max_num_steps": 200_000_000,
    # Success is decided by the planner; these thresholds are nominal.
    "reward_threshold": [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
    # Bounded per-step motion increments (xyz m, rpy rad, gripper) for safety.
    "action_scale": [0.02, 0.1, 1.0],
    # Grasp timing is planner-controlled; no fixed per-step gripper penalty.
    "enable_gripper_penalty": False,
    "compliance_param": compliance_param,
}


# Generic helpers (shared with dual_franka)


def strict_mapping(config_cls: type, mapping: dict[str, Any], *, where: str) -> dict[str, Any]:
    """将映射转换为字典，拒绝配置类未定义的字段。"""
    valid = frozenset(f.name for f in dataclasses.fields(config_cls))
    unknown = sorted(set(mapping) - valid)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}. Valid keys: {sorted(valid)}.")
    return dict(mapping)


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def load_mapping(path: str | Path) -> dict[str, Any]:
    """将机器人 YAML 读取为普通字典。"""
    config_path = Path(path).expanduser().resolve()
    raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"robot config must be a mapping: {config_path}")
    return raw


def flatten_control(control: dict[str, Any]) -> dict[str, Any]:
    """将嵌套控制默认值展开为环境服务配置。"""
    flat = {
        "move_timeout_s": float(control["move"]["timeout_s"]),
        "move_tolerance_m": float(control["move"]["tolerance_m"]),
        "rotate_timeout_s": float(control["rotate"]["timeout_s"]),
        "rotate_tolerance_rad": float(control["rotate"]["tolerance_rad"]),
        "iteration_multiplier": int(control["servo"]["iteration_multiplier"]),
        "min_iterations": int(control["servo"]["min_iterations"]),
        "gripper_settle_s": float(control["gripper"]["settle_s"]),
        "gripper_timeout_s": float(control["gripper"]["timeout_s"]),
        "gripper_max_iterations": int(control["gripper"]["max_iterations"]),
    }
    if "max_step_m" in control["move"]:
        flat["move_max_step_m"] = float(control["move"]["max_step_m"])
    if "max_step_rad" in control["rotate"]:
        flat["rotate_max_step_rad"] = float(control["rotate"]["max_step_rad"])
    return flat


@dataclass(frozen=True)
class FrankaRuntimeConfig:
    """保存生成的 RLinf 适配配置和原语参数。"""

    rlinf: DictConfig
    controller: dict[str, Any]


def load_runtime_config(path: str | Path | None, *, task_description: str) -> FrankaRuntimeConfig:
    """加载用户 YAML、合并开发默认值并创建适配器。"""
    # Lazy RLinf imports: keys are validated against these dataclasses (drift
    # guard), deferred so importing this module stays RLinf-free.
    from harnessvla.robot_runtime import FrankaConfig, FrankaEnvConfig

    user_config = load_mapping(path or get_robot_config_path())
    robot = require_mapping(user_config.get("robot"), "robot")
    end_effector = require_mapping(robot.get("end_effector"), "robot.end_effector")
    cameras = require_mapping(user_config.get("cameras"), "cameras")
    devices = require_mapping(cameras.get("devices"), "cameras.devices")
    workspace = require_mapping(user_config.get("workspace"), "workspace")

    camera_serials: list[str] = []
    camera_names: dict[str, str] = {}
    camera_types: set[str] = set()
    main_image_keys: list[str] = []
    for name, value in devices.items():
        device = require_mapping(value, f"cameras.devices.{name}")
        serial = str(device["serial"])
        camera_serials.append(serial)
        camera_names[serial] = str(name)
        camera_types.add(str(device.get("type", "realsense")))
        if bool(device.get("main", False)):
            main_image_keys.append(str(name))
    if len(main_image_keys) != 1:
        raise ValueError("exactly one camera device must set main: true")
    if len(camera_types) != 1:
        raise ValueError("single Franka currently requires one camera type")

    hardware = strict_mapping(
        FrankaConfig,
        {
            "robot_ip": robot["ip"],
            "backend": str(robot.get("backend", "franky")),
            "realtime_config": robot.get("realtime_config"),
            "camera_serials": camera_serials,
            "camera_type": camera_types.pop(),
            "gripper_type": end_effector.get("type", "franka"),
            "gripper_connection": end_effector.get("connection"),
            "node_rank": 0,
        },
        where="cluster.node_groups[].hardware.configs[]",
    )
    override_cfg = strict_mapping(
        FrankaEnvConfig,
        {
            **env_defaults,
            "task_description": task_description,
            "camera_names": camera_names,
            "target_ee_pose": list(workspace["target_ee_pose"]),
            "reset_ee_pose": list(workspace["reset_ee_pose"]),
            "ee_pose_limit_min": list(workspace["ee_pose_limit_min"]),
            "ee_pose_limit_max": list(workspace["ee_pose_limit_max"]),
        },
        where="env.eval.override_cfg",
    )

    rlinf = OmegaConf.create({
        "cluster": {
            "num_nodes": 1,
            "component_placement": {"env": {"node_group": "franka", "placement": 0}},
            "node_groups": [{"label": "franka", "node_ranks": 0, "hardware": {"type": "Franka", "configs": [hardware]}}],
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
                "no_gripper": False,
                "main_image_key": main_image_keys[0],
                "keyboard_reward_wrapper": None,
                "use_relative_frame": True,
                "video_cfg": {},
                "init_params": {"id": "HarnessVLAFrankaEnv-v1"},
                "override_cfg": override_cfg,
            }
        },
    })
    return FrankaRuntimeConfig(rlinf=rlinf, controller=flatten_control(CONTROL))
