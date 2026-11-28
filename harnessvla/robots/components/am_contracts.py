# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义动作模型通用的物理观测、控制规格、请求与预测结果数据格式。"""

from collections.abc import Sequence
from typing import Any, TypedDict
import numpy as np
from typing_extensions import NotRequired


class AMObservation(TypedDict):
    """保存物理图像、命名机器人状态和任务指令。"""

    images: dict[str, np.ndarray]
    state: dict[str, np.ndarray]
    instruction: str


class AMControlSpec(TypedDict):
    """描述原生动作顺序、单位、坐标与执行模式。"""

    embodiment: str
    action_space: str
    action_schema: list[str]
    action_type: str | None


class WAMModelMeta(TypedDict):
    """保存控制契约与权重输入要求。"""

    backend: str
    checkpoint: str
    control: AMControlSpec
    camera_roles: Sequence[str]
    state_schema: dict[str, int]
    chunk_size: int | None
    uses_sessions: bool
    # (maximum history length, joint target width); omission means no history input.
    joint_target_history_shape: NotRequired[tuple[int, int]]
    prediction_timeout_s: NotRequired[float]
    returns_future_observation: NotRequired[bool]
    returns_value: NotRequired[bool]
    metadata: NotRequired[dict[str, Any]]


class WAMRequest(AMObservation):
    """保存物理图像、命名状态和执行标识。"""

    embodiment: str
    action_space: str
    # Executed controller targets, oldest first; required when metadata declares it.
    joint_target_history: NotRequired[np.ndarray]


class WAMPrediction(TypedDict):
    """保存动作及可选预测，与仿真器状态分离。"""

    actions: np.ndarray
    future_observation: NotRequired[Any]
    value: NotRequired[float | np.ndarray | None]
    metadata: NotRequired[dict[str, Any]]
