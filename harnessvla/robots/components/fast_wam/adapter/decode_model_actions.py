# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 Fast-WAM 模型输出整理为平台动作。"""

from typing import Any
import numpy as np
from harnessvla.robots.components.am_contracts import WAMPrediction


def decode_libero(result: tuple[np.ndarray, dict]) -> WAMPrediction:
    """移除 RLinf 已解码并截断动作的批次维度。"""
    actions, metadata = result
    if actions.ndim != 3 or actions.shape[0] != 1:
        raise ValueError("RLinf Fast-WAM must return one batched action chunk")
    return WAMPrediction(actions=actions[0], metadata=metadata)


def decode_robotwin(result: dict, *, normalizer: Any, horizon: int, execute_steps: int) -> WAMPrediction:
    """原样返回反归一化后的官方 14 维关节动作。"""
    import torch

    action = result["action"]
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if tuple(action.shape) != (1, horizon, 14):
        raise ValueError(f"Fast-WAM actions must have [1,{horizon},14] shape")
    decoded_actions = normalizer.backward(action.detach().to(dtype=torch.float32, device="cpu"))
    actions = decoded_actions[0].numpy().astype(np.float32)
    if actions.shape != (horizon, 14):
        raise ValueError("Fast-WAM action normalizer changed the execution shape")
    # Check before prefix selection can hide invalid values.
    if not np.isfinite(actions).all():
        raise ValueError("Fast-WAM actions contain NaN or Inf")
    return WAMPrediction(actions=actions[:execute_steps])
