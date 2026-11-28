# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 Cosmos Policy 模型输出整理为平台动作。"""

from typing import Any
import numpy as np
from harnessvla.robots.components.am_contracts import WAMPrediction


def decode_libero(result: dict[str, Any], *, predict_future: bool = False) -> WAMPrediction:
    """直接返回官方接口已反归一化的 LIBERO 动作。"""
    future = result if predict_future else {}
    return WAMPrediction(
        actions=np.asarray(result["actions"], dtype=np.float32), future_observation=future.get("future_image_predictions"), value=future.get("value_prediction")
    )
