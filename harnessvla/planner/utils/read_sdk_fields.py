# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""统一读取不同 SDK 的事件字段，转换成可记录的 JSON。"""

from __future__ import annotations
import dataclasses
import json
from typing import Any


def get_field(value: Any, key: str, default: Any = None) -> Any:
    """从映射或 SDK 对象中读取字段。"""
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def unwrap(value: Any) -> Any:
    """展开 SDK 根模型。"""
    return getattr(value, "root", value)


def jsonable(value: Any, *, by_alias: bool = False) -> Any:
    """序列化 SDK 模型与数据类，摘要表示二进制内容。"""
    value = unwrap(value)
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True, by_alias=by_alias)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(field_name): jsonable(field_value, by_alias=by_alias) for field_name, field_value in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(field_value, by_alias=by_alias) for field_value in value]
    if isinstance(value, bytes):
        return {"type": "bytes", "size": len(value)}
    return value


def json_object(value: Any) -> dict[str, Any] | None:
    """从映射或 JSON 字符串读取对象。"""
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def int_field(value: Any, key: str) -> int:
    """读取整数计数，缺失或空值按零处理。"""
    return int(get_field(value, key, 0) or 0)
