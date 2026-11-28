# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""根据环境原生动作规格自动生成可供规划器调用的动作工具。"""

from __future__ import annotations
import json
from collections.abc import Callable
from typing import Any, Literal
from pydantic import Field, create_model
from harnessvla.tools import Tool, ToolResult


def direct_action_tool(specs: dict[str, dict[str, Any]], handler: Callable[..., ToolResult]) -> Tool:
    """根据环境动作布局构建工具及参数校验器。"""
    sizes = [len(spec["low"]) for spec in specs.values()]
    action_fields = {"values": (list[float], Field(min_length=min(sizes), max_length=max(sizes)))}
    if list(specs) != ["default"]:
        action_fields["action_type"] = (Literal[tuple(specs)], next(iter(specs)))
    args_schema = create_model("DirectActionArgs", **action_fields)
    return Tool(
        name="execute_action",
        description=(
            "Execute one native environment action alongside VLA and scripted primitives. "
            "Use the connected environment's layouts and per-coordinate bounds below "
            "(null means unbounded). " + json.dumps(specs, allow_nan=False)
        ),
        args_schema=args_schema,
        handler=handler,
        _input_schema=args_schema.model_json_schema(),
        action_source="direct",
    )
