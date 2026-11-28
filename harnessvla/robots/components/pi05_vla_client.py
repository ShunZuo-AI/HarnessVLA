# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将各机器人观测编码为 π0.5 输入，发送预测请求并移除返回的批次维度。"""

from __future__ import annotations
from typing import Any
import numpy as np
from harnessvla.robots.components.am_client_base import BaseVLAClient

# Obs encoder registry


def batch_views(views: Any, *, allow_multiple: bool = False) -> np.ndarray | None:
    """将可选相机图像转换为 uint8 并添加批次维度。"""
    if views is None:
        return None
    array = np.asarray(views)
    valid_ndims = (3, 4) if allow_multiple else (3,)
    if array.ndim not in valid_ndims:
        expected = "[H,W,3] or [N,H,W,3]" if allow_multiple else "[H,W,3]"
        raise ValueError(f"expected {expected} image, got shape {array.shape}")
    return array.astype(np.uint8)[None]


def encode_obs_libero(env_obs: dict) -> dict:
    """将单环境 LIBERO 观测编码为 OpenPI 批量输入。"""

    main = np.asarray(env_obs["main_images"])
    if main.ndim != 3:
        raise ValueError(f"expected [H,W,3] image, got shape {main.shape}")
    return {
        "main_images": main.astype(np.uint8)[None],
        "wrist_images": batch_views(env_obs.get("wrist_images")),
        "extra_view_images": batch_views(env_obs.get("extra_view_images")),
        "states": np.asarray(env_obs["states"], dtype=np.float32)[None],
        "task_descriptions": [str(env_obs.get("task_descriptions") or "")],
    }


def encode_obs_robolab(env_obs: dict) -> dict:
    """为双相机 Pi0.5 策略编码 RoboLab DROID 观测。"""
    main = np.asarray(env_obs["main_images"])
    wrist = np.asarray(env_obs["wrist_images"])
    state = np.asarray(env_obs["states"], dtype=np.float32)
    instruction = env_obs["task_descriptions"]
    if main.shape != (224, 224, 3) or main.dtype != np.uint8:
        raise ValueError("RoboLab main image must be uint8 RGB [224,224,3]")
    if wrist.shape != main.shape or wrist.dtype != np.uint8:
        raise ValueError("RoboLab wrist image must be uint8 RGB [224,224,3]")
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("RoboLab DROID state must be finite [8]")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("RoboLab task instruction must be nonempty")
    return {"main_images": main[None], "wrist_images": wrist[None], "extra_view_images": None, "states": state[None], "task_descriptions": [instruction]}


def encode_obs_robodojo(env_obs: dict) -> dict:
    """将单环境 RoboDojo 观测编码为 OpenPI 批量输入。"""

    def _batch_view(camera: str) -> np.ndarray:
        try:
            color = env_obs["vision"][camera]["color"]
        except (KeyError, TypeError) as exception:
            raise ValueError(f"missing RoboDojo camera: vision/{camera}/color") from exception
        array = np.asarray(color)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"{camera}: expected [H,W,3] image, got {array.shape}")
        return array.astype(np.uint8)[None]

    parts = []
    for key, size in (("left_arm_joint_state", 6), ("right_arm_joint_state", 6), ("left_ee_joint_state", 1), ("right_ee_joint_state", 1)):
        try:
            value = env_obs["state"][key]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"missing RoboDojo state: state/{key}") from exc
        part = np.asarray(value, dtype=np.float32)
        if part.shape != (size,):
            raise ValueError(f"state/{key}: expected shape ({size},), got {part.shape}")
        parts.append(part)
    # Keep observed gripper values: 1.0 is open and 0.0 is closed.
    states = np.concatenate(parts)
    return {
        "main_images": _batch_view("cam_head"),
        "wrist_images": _batch_view("cam_left_wrist"),
        "extra_view_images": _batch_view("cam_right_wrist"),
        "states": states[None],
        "task_descriptions": [str(env_obs.get("instruction") or "")],
    }


def encode_obs_franka(env_obs: dict) -> dict:
    """将单臂 Franka 观测编码为 OpenPI 批量输入。"""
    main = np.asarray(env_obs["main_images"])
    if main.ndim != 3:
        raise ValueError(f"expected [H,W,3] image, got shape {main.shape}")
    states = np.asarray(env_obs["states"], dtype=np.float32)
    if states.ndim != 1:
        raise ValueError(f"states must be single-env shape [state_dim]; got {states.shape}")
    return {
        "main_images": main.astype(np.uint8)[None],
        "wrist_images": None,
        "extra_view_images": batch_views(env_obs.get("extra_view_images"), allow_multiple=True),
        "states": states[None],
        "task_descriptions": [str(env_obs.get("task_descriptions") or "")],
    }


def encode_obs_dual_franka(env_obs: dict) -> dict:
    """将双臂 Franka 观测编码为 OpenPI 批量输入。"""
    main = np.asarray(env_obs["main_images"])
    if main.ndim != 3:
        raise ValueError(f"expected [H,W,3] image, got shape {main.shape}")
    extras = np.asarray(env_obs["extra_view_images"])
    if extras.ndim != 4:
        raise ValueError(f"extra_view_images must be [N,H,W,3]; got shape {extras.shape}")
    states = np.asarray(env_obs["states"], dtype=np.float32)
    if states.ndim != 1:
        raise ValueError(f"states must be single-env shape [state_dim]; got {states.shape}")
    return {
        "main_images": main.astype(np.uint8)[None],
        "wrist_images": None,
        "extra_view_images": extras.astype(np.uint8)[None],
        "states": states[None],
        "task_descriptions": [str(env_obs.get("task_descriptions") or "")],
    }


def encode_obs_yam(env_obs: dict) -> dict:
    """编码 YAM 顶部、双腕图像和 14 维关节状态。"""
    main = np.asarray(env_obs["main_images"])
    extras = np.asarray(env_obs["extra_view_images"])
    states = np.asarray(env_obs["states"], dtype=np.float32)
    description = env_obs.get("task_descriptions")
    if main.ndim != 3 or main.shape[-1] != 3 or main.dtype != np.uint8:
        raise ValueError("YAM main_images must be uint8 RGB [H,W,3]")
    if extras.shape != (2, *main.shape) or extras.dtype != np.uint8:
        raise ValueError("YAM extra_view_images must be uint8 RGB [2,H,W,3], ordered left/right")
    if states.shape != (14,) or not np.isfinite(states).all():
        raise ValueError("YAM states must be finite [14]")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("YAM task_descriptions must be a nonempty instruction")
    return {"main_images": main[None], "wrist_images": None, "extra_view_images": extras[None], "states": states[None], "task_descriptions": [description]}


# 客户端与服务端必须注册相同的机器人编码和平台。
_ENCODE_OBS: dict[str, Any] = {
    "libero": encode_obs_libero,
    "robolab": encode_obs_robolab,
    "robodojo": encode_obs_robodojo,
    "franka": encode_obs_franka,
    "dual_franka": encode_obs_dual_franka,
    "yam": encode_obs_yam,
}


# Client


class Pi05VLAClient(BaseVLAClient):
    """通过 RPC 调用 Pi0.5，并按机器人类型编码观测。"""

    def __init__(self, client, *, embodiment: str):
        super().__init__(client)
        if embodiment not in _ENCODE_OBS:
            raise ValueError(f"unknown pi05 client embodiment: {embodiment!r}; registered={list(_ENCODE_OBS)}")
        self._embodiment = embodiment

    def encode_obs(self, env_obs: dict) -> dict:
        """选择机器人对应的观测编码器。"""
        return _ENCODE_OBS[self._embodiment](env_obs)

    def status(self, *, timeout_s: float = 10) -> dict[str, Any]:
        """通过模型状态接口读取预测动作块长度。"""
        return self._client.call("vla.status", timeout_s=timeout_s)

    def predict(self, env_obs: dict, options: dict | None = None) -> np.ndarray:
        """编码观测并请求预测，移除批次维度后返回动作。"""
        openpi_obs = self.encode_obs(env_obs)
        actions = np.asarray(super().predict(openpi_obs, options))
        return actions[0]
