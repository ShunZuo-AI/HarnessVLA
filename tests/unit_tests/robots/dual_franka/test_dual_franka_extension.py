# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证机器人注册、参数配置与运行入口。

Offline tests for dual-Franka environment discovery and config loading."""

from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace
import pytest
from environments.real_world.dual_franka import get_robot_spec
from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import load_runtime_config
from harnessvla.environment_runtime.discover_robot_environments import enumerate_robots
from harnessvla.environment_runtime.discover_robot_environments import get_robot_spec as resolve_robot_spec


@pytest.mark.parametrize("task_id", [0, 1, 2])
def test_named_task_memory_preserves_flash_task_id(monkeypatch, dual_franka_robot_config, task_id):
    from harnessvla.cli.run_planner_session import build_argument_parser

    robot_spec = get_robot_spec()
    argument_parser = build_argument_parser()
    robot_spec.add_cli_args(argument_parser, use_dashboard=False)
    command_line_options = argument_parser.parse_args(["--robot", "dual_franka", "--task-id", str(task_id)])
    command_line_options.robot_config = str(dual_franka_robot_config)
    config = robot_spec.parse_config(command_line_options)
    assert (config.recipe_tag == f"dual_franka_t{task_id}") is (task_id == 0)
    assert config.prompt_vars["recipe_tag"] == config.recipe_tag
    assert Path(config.prompt_vars["memory_inbox"]).name == config.recipe_tag
    card_tag = f"dual_franka_t{task_id}"
    toolkit = SimpleNamespace(flash_options={"card": {"task": card_tag}})
    calls = []
    monkeypatch.setattr(
        "environments.real_world.franka.recorded_task_replay.run_replay_plan.replay_card", lambda toolkit, tag, note: calls.append(tag) or {"done": True}
    )
    assert robot_spec.run_flash(toolkit, config.recipe_tag, lambda text: None)["done"]
    assert calls == [card_tag]
    with pytest.raises(ValueError, match="does not match"):
        robot_spec.run_flash(toolkit, "different_task", lambda text: None)


def test_dual_franka_extension_is_discoverable():
    assert "dual_franka" in enumerate_robots()
    robot_spec = resolve_robot_spec("dual_franka")
    assert robot_spec.name == "dual_franka"
    assert robot_spec.supports_exploration is True
    assert get_robot_spec().name == robot_spec.name
    runtime_components = {item["name"] for item in robot_spec.resolve_dashboard(argparse.Namespace())["runtime_components"]}
    assert "sam3" in runtime_components


def test_franka_extensions_declare_real_robot():
    single = resolve_robot_spec("franka")
    dual = resolve_robot_spec("dual_franka")
    assert single.is_real_robot and dual.is_real_robot


def test_dual_franka_uses_harnessvla_owned_robot_config(fake_rlinf_realworld_modules, monkeypatch):
    from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import load_mapping

    config_path = Path(__file__).parents[4] / "environments/real_world/dual_franka/robot_connection_and_control/robot_settings.example.yaml"
    runtime_config = load_runtime_config(None, task_description="test task")
    config = runtime_config.rlinf

    assert config_path.is_file()
    assert config.env.eval.init_params.id == "HarnessVLADualFrankaTCPEnv-v1"
    assert config.env.eval.override_cfg.task_description == "test task"
    assert runtime_config.controller["move_tolerance_m"] == 0.006
    assert runtime_config.controller["rotate_tolerance_rad"] == 0.04
    assert runtime_config.controller["iteration_multiplier"] == 50
    assert runtime_config.controller["min_iterations"] == 200
    assert runtime_config.controller["gripper_settle_s"] == 1.5
    thresholds = runtime_config.controller["joint_health_thresholds"]
    assert thresholds["left"] == thresholds["right"]
    assert thresholds == load_mapping(config_path)["joint_health"]["thresholds"]
    assert runtime_config.controller["rotate_max_drift_m"] == 0.10
    raw = load_mapping(config_path)
    monkeypatch.setattr("environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings.load_mapping", lambda path: raw)
    for rotation_hold, expected in [({}, 0.10), ({"max_drift_m": 0.03}, 0.03)]:
        raw["rotation_hold"] = rotation_hold
        runtime_config = load_runtime_config(None, task_description="test task")
        assert runtime_config.controller["rotate_max_drift_m"] == expected
