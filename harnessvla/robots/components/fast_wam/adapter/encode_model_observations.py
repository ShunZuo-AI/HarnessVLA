# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将机器人原生物理观测编码为 Fast-WAM 的模型输入。"""

from typing import Any
import numpy as np
from PIL import Image


def quaternion_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    # Match Fast-WAM/robosuite's quaternion branch, including negative w.
    # scipy's shortest-rotation convention differs for that branch.
    w = np.clip(quaternion[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - w * w)
    if denominator == 0:
        return np.zeros(3, dtype=np.float32)
    return quaternion[:3] * (2.0 * np.arccos(w) / denominator)


def encode_libero(request: dict, *, processor: Any) -> dict[str, Any]:
    """将物理观测转换为 RLinf 批量 LIBERO 策略输入。"""
    state = request["state"]
    proprio = np.concatenate((state["eef_position"], quaternion_to_axis_angle(state["eef_quaternion_xyzw"]), state["gripper_qpos"])).astype(np.float32)
    # Physical views have the vertical flip; RLinf's policy expects the
    # official 180-degree orientation. RLinf owns resizing and normalization.
    return {
        "main_images": np.ascontiguousarray(request["images"]["primary"][:, ::-1])[None],
        "wrist_images": np.ascontiguousarray(request["images"]["wrist"][:, ::-1])[None] if processor.num_output_cameras == 2 else None,
        "states": proprio[None],
        "task_descriptions": [request["instruction"]],
    }


def encode_robotwin(request: dict, *, processor: Any, device: str, dtype: Any, prompt_template: str, state_key: str) -> dict[str, Any]:
    """匹配上游头部与双腕图像布局和关节动作字段。"""
    import torch

    camera_images = [
        np.asarray(Image.fromarray(request["images"][role]).resize(size, Image.Resampling.BILINEAR))
        for role, size in (("head", (320, 256)), ("left_wrist", (160, 128)), ("right_wrist", (160, 128)))
    ]
    image = np.concatenate((camera_images[0], np.concatenate(camera_images[1:], axis=1)), axis=0)
    state = torch.tensor(request["state"]["joint_targets"], dtype=torch.float32)
    batch = processor.action_state_transform({"state": {state_key: state[None]}})
    batch = processor.normalizer.forward(batch)
    pixels = torch.tensor(image).permute(2, 0, 1)[None].to(device=device, dtype=dtype)
    return {"prompt": prompt_template.format(task=request["instruction"]), "input_image": pixels * (2.0 / 255.0) - 1.0, "proprio": batch["state"][state_key]}
