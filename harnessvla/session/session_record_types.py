# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义任务、模型调用、工具、观测、动作和预测等轨迹记录结构。"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, TypeAlias
import numpy as np


@dataclass
class MissingInfo:
    """描述字段缺失的原因。"""

    reason: Literal["pending", "not_exposed", "not_recorded", "capture_failed", "not_applicable"]
    detail: str


@dataclass
class ArtifactRef:
    """引用轨迹目录下的数组或字节附件。"""

    path: str
    kind: Literal["ndarray", "bytes"]
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    media_type: str | None = None
    # Prefix for restoring a Base64 string; None keeps the value as bytes.
    base64_prefix: str | None = None


@dataclass
class DataRef:
    """用相对根目录的 JSON Pointer 引用不可变记录。"""

    record_type: Literal["observation", "tool_call"]
    record_id: str
    path: str


DataValue: TypeAlias = bool | int | float | str | None | list["DataValue"] | dict[str, "DataValue"] | np.ndarray | np.generic | bytes | ArtifactRef | DataRef


@dataclass
class Payload:
    """保存原生内容，区分数据缺失和已记录的空值。"""

    format: str
    data: DataValue
    format_version: str | None = None  # Source format or SDK version.
    # Completeness is relative to this format's capture boundary.
    completeness: Literal["complete", "partial", "unknown"] = "unknown"
    missing: dict[str, MissingInfo] = field(default_factory=dict)
    # JSON Pointers into data; this storage hint is omitted from saved records.
    inline_array_paths: tuple[str, ...] = ()
    # JSON Pointers to Base64 strings and their prefixes; omitted from saved records.
    base64_paths: dict[str, str] = field(default_factory=dict)


@dataclass
class TaskRecord:
    """保存任务元数据和执行结果。"""

    task_id: str
    instruction: str
    config: Payload
    status: Literal["running", "completed", "failed", "cancelled"]
    started_at: datetime
    ended_at: datetime | None = None
    stop_reason: str | None = None
    result: Payload | None = None


@dataclass
class PlannerRecord:
    """保存单次模型请求、响应及其工具调用。"""

    planner_id: str
    backend: str
    status: Literal["open", "completed", "failed", "cancelled"]  # Model call only.
    request: Payload | None = None  # Actual context, including messages and tools.
    response: Payload | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)  # Response order.
    source_ids: dict[str, str] = field(default_factory=dict)  # Namespaced backend IDs.
    started_at: datetime | None = None
    ended_at: datetime | None = None
    missing: dict[str, MissingInfo] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    """记录工具调用及执行前后的观测边界。"""

    tool_call_id: str
    planner_id: str | None
    origin: Literal["model", "program", "unknown"]
    name: str
    arguments: Payload
    status: Literal["requested", "running", "completed", "failed", "cancelled", "not_executed", "unknown"]
    source_ids: dict[str, str] = field(default_factory=dict)
    effective_instruction: str | None = None
    model_config: Payload | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    raw_result: Payload | None = None
    feedback: Payload | None = None  # Actual adapter return to the planner or SDK.
    before_observation_id: str | None = None
    after_observation_id: str | None = None
    missing: dict[str, MissingInfo] = field(default_factory=dict)


@dataclass
class ObservationRecord:
    """保存可由观测标识共享的原生环境数据。"""

    observation_id: str
    payload: Payload
    captured_at: datetime | None = None
    missing: dict[str, MissingInfo] = field(default_factory=dict)


@dataclass
class ActionRecord:
    """记录已确认执行的原生控制动作和结果。"""

    action_id: str
    tool_call_id: str
    source: Literal["vla", "tool_computed", "direct"]
    action: Payload
    before_observation_id: str | None
    after_observation_id: str | None
    executed_at: datetime | None = None
    result: Payload | None = None
    missing: dict[str, MissingInfo] = field(default_factory=dict)


@dataclass
class PredictionRecord:
    """记录 VLA 预测上下文及其已执行动作引用。"""

    prediction_id: str
    planner_id: str | None
    tool_call_id: str
    instruction: str
    action_ids: list[str]
    missing: dict[str, MissingInfo] = field(default_factory=dict)
