# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义任务字段、运行组件、相机通道等网页配置的数据结构。"""

from __future__ import annotations
from typing import Literal, TypedDict


class TaskFieldSpecRequired(TypedDict):
    name: str


class TaskFieldSpec(TaskFieldSpecRequired, total=False):
    kind: Literal["integer"]
    minimum: int
    choices: tuple[str, ...]
    suggestions: tuple[str, ...]


class TaskSpec(TypedDict):
    command: str
    usage: str
    fields: tuple[TaskFieldSpec, ...]
    display: str
    output_slug: str


class RuntimeComponentSpecRequired(TypedDict):
    name: str
    label: str
    scope: Literal["shared", "unique"]


class RuntimeComponentSpec(RuntimeComponentSpecRequired, total=False):
    planners: tuple[str, ...]


class DashboardSpecRequired(TypedDict):
    task: TaskSpec
    runtime_components: tuple[RuntimeComponentSpec, ...]
    primitives: tuple[str, ...]


class DashboardSpec(DashboardSpecRequired, total=False):
    external_env: bool
    # A message directs the operator elsewhere; None requests guarded continuation.
    operator_commands: dict[str, str | None]
