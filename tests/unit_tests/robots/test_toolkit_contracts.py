# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证工具注册及执行接口。"""

from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import pytest
from environments.simulation.libero import register_robot_environment as libero_robot_spec
from environments.simulation.libero.planner_tools import planner_tool_registration as libero_toolkit
from environments.simulation.robocasa import register_robot_environment as robocasa_robot_spec
from environments.simulation.robocasa.planner_tools import planner_tool_registration as robocasa_toolkit
from environments.simulation.robotwin import register_robot_environment as robotwin_robot_spec
from environments.simulation.robotwin.planner_tools import planner_tool_registration as robotwin_toolkit
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.environment_runtime import RunConfig
from harnessvla.tools.shared_planner_tools import CommonTools


def run_config(memory_dir: Path, *, recipe_tag: str = "cell-s0") -> RunConfig:
    return RunConfig(recipe_tag=recipe_tag, output_dir=memory_dir.parent / "run", prompt_vars={"memory_dir": str(memory_dir)}, task_desc={})


@pytest.mark.parametrize(
    ("robot_spec", "toolkit_module", "toolkit_name", "configured_leaf"),
    [(robocasa_robot_spec, robocasa_toolkit, "RoboCasaToolkit", "memory"), (robotwin_robot_spec, robotwin_toolkit, "RoboTwinToolkit", "memory")],
)
def test_evaluation_toolkit_factories_use_configured_read_only_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, robot_spec: Any, toolkit_module: Any, toolkit_name: str, configured_leaf: str
) -> None:
    captured_options: dict[str, Any] = {}

    def fake_toolkit(**kwargs: Any) -> SimpleNamespace:
        captured_options.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(toolkit_module, toolkit_name, fake_toolkit)
    resources_dir = tmp_path / robot_spec.__name__
    configured_dir = resources_dir / configured_leaf
    memory_dir = resources_dir / "memory"
    config = run_config(configured_dir)
    if robot_spec is robocasa_robot_spec:
        (memory_dir / "global").mkdir(parents=True)
        (memory_dir / "global/GLOBAL_MEMORY.md").write_text("# Global memory\n")
        config.output_dir.mkdir(parents=True)
        config.task_desc["task_name"] = "OpenDrawer"

    toolkit = robot_spec.get_toolkit(runtime_kwargs={"env": "offline"}, dashboard_events=NullDashboardEventSink(), config=config)

    assert toolkit.memory.root == memory_dir.resolve()
    write = CommonTools(memory=toolkit.memory).write_text_file
    with pytest.raises(PermissionError, match="writing to memory is denied"):
        write(str(memory_dir / "global" / "strategy.md"), "changed")
    assert captured_options["runtime_kwargs"] == {"env": "offline"}


@pytest.mark.parametrize(
    ("robot_name", "robot_spec", "toolkit_module", "toolkit_name"),
    [("libero", libero_robot_spec, libero_toolkit, "LiberoToolkit"), ("robotwin", robotwin_robot_spec, robotwin_toolkit, "RoboTwinToolkit")],
)
def test_toolkit_factories_fall_back_to_each_robot_memory_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, robot_name: str, robot_spec: Any, toolkit_module: Any, toolkit_name: str
) -> None:
    default_memory = tmp_path / robot_name / "memory"
    monkeypatch.setattr(robot_spec, "get_memory_dir", lambda requested_robot: default_memory if requested_robot == robot_name else None)
    monkeypatch.setattr(toolkit_module, toolkit_name, lambda **kwargs: SimpleNamespace(**kwargs))
    config = RunConfig(recipe_tag="cell-s0", output_dir=tmp_path / "run", prompt_vars={}, task_desc={})

    toolkit = robot_spec.get_toolkit(runtime_kwargs={}, dashboard_events=NullDashboardEventSink(), config=config)

    assert toolkit.memory.root == default_memory.resolve()
