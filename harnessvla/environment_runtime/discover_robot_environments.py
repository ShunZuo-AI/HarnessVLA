# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""按名称发现机器人扩展，加载配置与工具集。"""

from __future__ import annotations
import importlib
import pkgutil
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, Protocol, cast
from environments import real_world, simulation
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.utils.project_paths_and_devices import get_repo_root
from harnessvla.utils.run_logging import get_logger

logger = get_logger("robots")

if TYPE_CHECKING:
    from harnessvla.tools.schedule_planner_tools import Toolkit

# 源码检出中的环境接入包与 harnessvla 并列，启动时将其父目录加入搜索路径。
repository_root = str(get_repo_root())
if repository_root not in sys.path:
    sys.path.insert(0, repository_root)


class RobotExtension(Protocol):
    """机器人包向框架提供的两个工厂入口。"""

    def get_robot_spec(self) -> RobotSpec: ...

    def get_toolkit(self, **toolkit_options: Any) -> Toolkit: ...


def environment_modules() -> dict[str, str]:
    """按环境名称索引仿真和真机接入包。"""
    modules = {}
    for category in (simulation, real_world):
        for module in pkgutil.iter_modules(category.__path__):
            if not module.ispkg or module.name.startswith("_"):
                continue
            if module.name in modules:
                raise ValueError(f"duplicate environment name: {module.name!r}")
            modules[module.name] = f"{category.__name__}.{module.name}"
    return modules


def resolve_robot(name: str) -> RobotExtension:
    """按名称加载环境，无需预先导入其他环境的依赖。"""
    if not name:
        raise ValueError("robot name must be non-empty")
    module = environment_modules().get(name.lower())
    if module is None:
        raise ValueError(f"unknown robot: {name.lower()!r}")
    return cast(RobotExtension, importlib.import_module(module))


def enumerate_robots() -> tuple[str, ...]:
    """列出可用的执行环境。"""
    return tuple(sorted(environment_modules()))


def get_robot_spec(name: str) -> RobotSpec:
    """读取指定机器人的配置、提示词和运行入口。"""
    return resolve_robot(name).get_robot_spec()


def close_failed_toolkit(toolkit: Toolkit) -> None:
    """注册失败时释放工具集，保留注册异常作为主要错误。"""
    try:
        toolkit.close()
    except Exception:
        logger.warning("Failed to close toolkit after MCP registration error", exc_info=True)


def get_toolkit(name: str, **kwargs: Any) -> Toolkit:
    """创建机器人工具集；外部工具注册失败时释放已创建的资源。"""
    toolkit = resolve_robot(name).get_toolkit(**kwargs)
    run_config: RunConfig | None = kwargs.get("config")
    if run_config is None or not run_config.mcp_servers:
        return toolkit

    with ExitStack() as registration_cleanup:
        registration_cleanup.callback(close_failed_toolkit, toolkit)
        toolkit.add_mcp_servers(run_config.mcp_servers)
        registration_cleanup.pop_all()
    return toolkit
