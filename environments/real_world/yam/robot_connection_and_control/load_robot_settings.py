# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""yam 接入，读取本机机器人配置，组合任务参数并适配 RLinf 运行环境。"""

from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from omegaconf import OmegaConf
from environments.real_world.yam.robot_tasks.robot_task_descriptions import resolve_task_language

default_config = Path(__file__).with_name("robot_settings.example.yaml")
EPISODE_STEPS = 1000

task_keys = ("task_id", "task_name", "task_language", "task_description", "seed", "max_episode_steps")


def load_mapping(path: str | Path | None = None) -> dict[str, Any]:
    """将机器人 YAML 读取为映射，None 使用示例配置。"""
    config_path = Path(path).expanduser().resolve() if path else default_config
    if config_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"YAM robot config must be a YAML file: {config_path}")
    raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"YAM robot config must be a mapping: {config_path}")
    return raw


def load_config(
    path: str | Path | None = None, *, task_id: int, task_language: str | None = None, seed: int = 0, max_episode_steps: int = EPISODE_STEPS
) -> dict[str, Any]:
    """返回 YAM 环境和相机组件使用的扁平配置。"""
    language = resolve_task_language(task_id, task_language)
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(max_episode_steps, bool) or int(max_episode_steps) <= 0:
        raise ValueError("max_episode_steps must be a positive integer")

    user_config = load_mapping(path)
    duplicated = sorted(set(user_config) & set(task_keys))
    if duplicated:
        raise ValueError(f"task fields must come from CLI flags, not the robot YAML: {duplicated}")
    control = user_config.pop("control", {})
    if not isinstance(control, dict):
        raise ValueError("control must be a mapping of primitive-control knobs")
    collisions = sorted(set(user_config) & set(control))
    if collisions:
        raise ValueError(f"control fields duplicate top-level robot fields: {collisions}")
    return {**user_config, **control, "task_id": task_id, "task_language": language, "seed": int(seed), "max_episode_steps": int(max_episode_steps)}


def validate_site_poses(config: dict[str, Any]) -> None:
    """硬件打开前校验重置与停放位姿。"""
    from environments.real_world.yam.robot_connection_and_control.arm_kinematics_and_collision_checks import as_qpos14, joint_limits_from_config

    lower, upper = joint_limits_from_config(config)
    for name in ("reset", "park_on_close"):
        pose = config.get(name)
        if not isinstance(pose, dict) or type(pose.get("enabled")) is not bool:
            raise ValueError(f"{name} must be a mapping with boolean enabled")
        if name == "park_on_close" and not pose["enabled"]:
            raise ValueError("site config must enable park_on_close")
        if not pose["enabled"]:
            continue
        left, right = pose.get("left_qpos"), pose.get("right_qpos")
        if not isinstance(left, list) or not isinstance(right, list):
            raise ValueError(f"{name} must specify left_qpos and right_qpos")
        target = as_qpos14([*left, *right], name=f"{name} pose")
        joints = target.reshape(2, 7)[:, :6]
        if np.any(joints < lower) or np.any(joints > upper):
            raise ValueError(f"{name} pose exceeds joint limits")
        for key in ("duration_s", "max_joint_delta", "tolerance", "timeout_s"):
            value = pose.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name}.{key} must be a positive finite number")
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name}.{key} must be a positive finite number")
