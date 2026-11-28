# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义原生扁平动作向量的格式和校验规则。"""

from __future__ import annotations
from typing import Any
import numpy as np


def box_action_spec(low: Any, high: Any, description: str) -> dict[str, Any]:
    """序列化逐维动作边界，无界值使用 None。"""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if low.ndim != 1 or not low.size or high.shape != low.shape:
        raise ValueError("action bounds must be nonempty vectors of equal shape")
    if np.isnan(low).any() or np.isnan(high).any() or (low > high).any():
        raise ValueError("invalid environment action bounds")
    return {
        "description": description,
        "low": [float(bound) if np.isfinite(bound) else None for bound in low],
        "high": [float(bound) if np.isfinite(bound) else None for bound in high],
    }


def validate_action(values: Any, spec: dict[str, Any]) -> np.ndarray:
    """按当前环境边界校验原生动作。"""
    action = np.asarray(values, dtype=float)
    low = np.asarray([x if x is not None else -np.inf for x in spec["low"]])
    high = np.asarray([x if x is not None else np.inf for x in spec["high"]])
    if action.shape != low.shape or not np.isfinite(action).all():
        raise ValueError(f"values must contain {len(low)} finite numbers")
    if (action < low).any() or (action > high).any():
        raise ValueError("action values are outside the environment's bounds")
    return action
