# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义任务收尾所需的数据，并提供原子写入结果 JSON 的工具。"""

from __future__ import annotations
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunFinalizationContext:
    """保存任务收尾所需的运行状态。"""

    output_dir: Path
    robot_name: str
    task_desc: Mapping[str, Any]
    environment_success: bool | None
    agent_error: str | None
    elapsed_s: float
    planner: str
    model: str | None
    reasoning_effort: str
    max_turns: int
    planner_timeout_s: int | None
    finish_result: Mapping[str, Any] | None
    stats: Mapping[str, Any]
    environment_metrics: Mapping[str, Any] = field(default_factory=dict)


RunFinalizer = Callable[[RunFinalizationContext], Path | str | None]


def write_json_atomic(destination: Path | str, record: Mapping[str, Any]) -> Path:
    """原子写入 JSON 并返回文件路径。"""
    path = Path(destination)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file_handle:
            json.dump(record, file_handle, indent=2)
            file_handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
