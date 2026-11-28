# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将张量等数据转成可跨进程传输的 NumPy/普通对象树。"""

from __future__ import annotations
import dataclasses
from typing import Any


def to_numpy_tree(value: Any) -> Any:
    """递归转换张量和嵌套数据，使其可安全序列化。"""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    if dataclasses.is_dataclass(value):
        return to_numpy_tree(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {key: to_numpy_tree(child_value) for key, child_value in value.items()}
    if isinstance(value, list):
        return [to_numpy_tree(child_value) for child_value in value]
    if isinstance(value, tuple):
        return tuple(to_numpy_tree(child_value) for child_value in value)
    return value
