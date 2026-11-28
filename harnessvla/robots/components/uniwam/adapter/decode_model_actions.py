# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 UniWAM 模型输出整理为平台动作。"""

import numpy as np
from harnessvla.robots.components.am_contracts import WAMPrediction


def decode_robotwin(actions: np.ndarray) -> WAMPrediction:
    """返回原生 qpos14 动作，由公共客户端校验。"""
    joint_targets = np.asarray(actions, dtype=np.float64)
    return {"actions": joint_targets}
