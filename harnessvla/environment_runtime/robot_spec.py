# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义通用 RobotSpec 和 RunConfig，描述一种机器人的接入接口与单次任务配置。"""

from __future__ import annotations
import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from harnessvla.dashboard.dashboard_configuration import DashboardSpec
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.environment_runtime.prompt_bundle import PromptBundle
from harnessvla.evaluation import RunFinalizer

if TYPE_CHECKING:
    from harnessvla.utils.manage_background_processes import ProcessDaemon
    from harnessvla.utils.mcp_servers import McpServerSpec


@dataclass(frozen=True)
class RunConfig:
    """保存解析后的单次运行标识与配置。"""

    recipe_tag: str
    output_dir: Path
    prompt_vars: dict[str, Any]
    task_desc: dict[str, Any]
    enable_direct_action: bool = False
    #: 合并机器人配置与 CLI 提供的外部 MCP 服务。
    mcp_servers: tuple["McpServerSpec", ...] = ()


@dataclass(frozen=True)
class RobotSpec:
    """定义机器人配置、提示词和运行钩子。"""

    name: str
    prompts: PromptBundle
    add_cli_args: Callable[[argparse.ArgumentParser, bool], None]
    parse_config: Callable[[argparse.Namespace], RunConfig]
    init_runtime: Callable[[argparse.Namespace, Path, DashboardEventSink, set[str] | None], tuple[list["ProcessDaemon"], dict[str, Any]]]
    #: 运行时能力决定提示词变量；工具集与提示词必须使用同一组事实。
    prepare_prompt_vars: Callable[[argparse.Namespace, RunConfig, dict[str, Any]], dict[str, Any]] | None = None
    #: Resolve Dashboard configuration from session options; None disables it.
    resolve_dashboard: Callable[[argparse.Namespace], DashboardSpec] | None = None
    #: Physical scene restoration requires operator involvement, not simulator reset.
    #: Operator input requires an exclusive terminal unless an external ENV owns it.
    is_real_robot: bool = False
    #: 支持探索模式，由机器人负责重置语义。
    supports_exploration: bool = False
    #: 支持人工探索；操作员确认成功后才发布记忆。
    supports_human_interactive_exploration: bool = False
    memory_repo_id: str = "RLinf/RPent-memory"
    #: Validate robot arguments without I/O before CLI or Dashboard services start.
    validate_args: Callable[[argparse.Namespace], None] | None = None
    #: 任务启动前同步记忆并设置 memory_dir；Dashboard 等配置确定后执行。
    prepare_memory: Callable[[argparse.Namespace, RunConfig], None] | None = None
    finalize_run: RunFinalizer | None = None
    #: 回放当前任务计划，返回包含 done 的结果。
    run_flash: Callable[[Any, str, Callable[[str], None]], dict[str, Any]] | None = None
    #: 定义动作与状态的有序字段、数据类型和轨迹导出布局。
    flywheel: dict[str, Any] | None = None
