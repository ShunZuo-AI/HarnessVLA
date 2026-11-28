# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 Cosmos3 模型输出整理为平台动作。"""

from typing import Any
from harnessvla.robots.components.am_contracts import WAMPrediction


def decode_libero(result: tuple[dict, dict], *, policy: Any) -> WAMPrediction:
    """还原 LIBERO 控制约定后移除动作批次维度。"""
    from harnessvla.robot_runtime import prepare_actions_for_libero

    response, state = result
    predicted_actions, _ = policy.parse_response(response, state)
    if predicted_actions.ndim != 3 or predicted_actions.shape[0] != 1:
        raise ValueError("Cosmos3 must return one batched action chunk")
    predicted_actions = prepare_actions_for_libero(predicted_actions[0].cpu().numpy(), model_type="cosmos3")
    return WAMPrediction(actions=predicted_actions)
