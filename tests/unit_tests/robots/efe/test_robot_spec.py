# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证机器人配置和运行入口。

EFE robot registration and configuration contracts."""

from __future__ import annotations
import argparse
import copy
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
import pytest
from environments.simulation.efe.planner_tools.planner_tool_registration import EfeToolkit
from environments.simulation.efe.register_robot_environment import (
    _prepare_prompt_vars,
    _validate_args,
    add_robot_arguments,
    get_robot_spec,
    get_toolkit,
    parse_run_config,
)
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.environment_runtime.robot_spec import RobotSpec
from harnessvla.evaluation import RunFinalizationContext
from harnessvla.planner.planner_interface import PlannerResult
from harnessvla.utils.run_logging import init_output_dir
from tests.unit_tests.robots.efe.efe_support import SPEC, FakeEfeClient


@pytest.fixture(autouse=True)
def restore_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """恢复任务配置绑定的工作目录，避免影响后续测试。"""
    if "HARNESSVLA_REPO_ROOT" in os.environ:
        monkeypatch.setenv("HARNESSVLA_REPO_ROOT", os.environ["HARNESSVLA_REPO_ROOT"])
    else:
        monkeypatch.delenv("HARNESSVLA_REPO_ROOT", raising=False)


def _args(tmp_path: Path) -> argparse.Namespace:
    instruction = tmp_path / "task" / "instruction.md"
    instruction.parent.mkdir(parents=True)
    instruction.write_text("Pick up the tube.\n", encoding="utf-8")
    return argparse.Namespace(
        instruction_file=instruction,
        task_name=None,
        workdir=tmp_path,
        output_dir=tmp_path / "logs",
        memory_dir=None,
        memory_repo=None,
        explore=False,
        planner="api",
        codex_sandbox="full-access",
        efe_base_url=None,
        efe_connect_timeout_s=30.0,
        efe_trial_timeout_s=None,
        efe_skills=True,
    )


def test_spec_exposes_prompts_and_runtime_hooks():
    robot_spec = get_robot_spec()

    assert isinstance(robot_spec, RobotSpec)
    assert robot_spec.name == "efe"
    assert robot_spec.supports_exploration is False
    assert robot_spec.finalize_run is not None


def test_finalize_run_writes_efe_metrics_to_the_cli_result(tmp_path):
    context = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="efe",
        task_desc={"task": "pick"},
        environment_success=None,
        agent_error=None,
        elapsed_s=12.5,
        planner="codex",
        model="test-model",
        reasoning_effort="none",
        max_turns=20,
        planner_timeout_s=60,
        finish_result={"status": "completed"},
        stats={"usage_observed": True, "total_input_tokens": 10},
        environment_metrics={"efe_submit_calls": 2, "done_reason": "finished"},
    )
    finalizer = get_robot_spec().finalize_run

    assert finalizer is not None
    result_path = finalizer(context)
    result = json.loads(result_path.read_text(encoding="utf-8"))

    assert result_path.name == "efe-result.json"
    assert result["stats"]["total_input_tokens"] == 10
    assert result["metrics"]["efe_submit_calls"] == 2
    assert "reward" not in result


def test_cli_args_match_the_shared_robot_spec_contract(tmp_path):
    instruction = tmp_path / "instruction.md"
    instruction.write_text("Pick up the tube.\n", encoding="utf-8")
    argument_parser = argparse.ArgumentParser()
    add_robot_arguments(argument_parser, use_dashboard=False)

    command_line_options = argument_parser.parse_args(["--instruction-file", str(instruction)])

    assert command_line_options.instruction_file == instruction
    assert command_line_options.efe_skills is True
    assert command_line_options.efe_trial_timeout_s is None


def test_parse_config_uses_the_task_instruction(tmp_path):
    config = parse_run_config(_args(tmp_path))

    assert config.task_desc["instruction"] == "Pick up the tube.\n"
    assert config.prompt_vars["instruction"] == "Pick up the tube.\n"
    assert config.prompt_vars["workdir"] == str(tmp_path.resolve())
    assert config.recipe_tag.startswith("task_")


def test_parse_config_uses_an_explicit_task_name(tmp_path):
    """模拟指令上传到任务目录之外。"""
    args = _args(tmp_path)
    args.task_name = "pick_the_tube"

    config = parse_run_config(args)

    assert config.task_desc["task"] == "pick_the_tube"
    assert config.prompt_vars["task_name"] == "pick_the_tube"
    assert config.recipe_tag.startswith("pick_the_tube_")


def test_parse_config_binds_the_workspace_as_the_repo_root(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """规划器创建前必须绑定任务根目录。"""
    monkeypatch.delenv("HARNESSVLA_REPO_ROOT", raising=False)

    parse_run_config(_args(tmp_path))

    assert os.environ["HARNESSVLA_REPO_ROOT"] == str(tmp_path.resolve())


def test_parse_config_resolves_default_paths_under_the_workspace(tmp_path, monkeypatch: pytest.MonkeyPatch):
    args = _args(tmp_path)
    args.memory_dir = None
    args.output_dir = None
    monkeypatch.delenv("HARNESSVLA_REPO_ROOT", raising=False)

    config = parse_run_config(args)

    assert config.prompt_vars["memory_dir"] == str((tmp_path / "memory" / "efe").resolve())
    assert config.output_dir == (tmp_path / "logs" / config.output_dir.name).resolve()


def test_parse_config_keeps_an_explicit_repo_root(tmp_path, monkeypatch: pytest.MonkeyPatch):
    explicit = str(tmp_path / "repo")
    monkeypatch.setenv("HARNESSVLA_REPO_ROOT", explicit)

    parse_run_config(_args(tmp_path))

    assert os.environ["HARNESSVLA_REPO_ROOT"] == explicit


def test_parse_config_uses_the_shared_prompt_variables(tmp_path):
    args = _args(tmp_path)

    config = parse_run_config(args)

    assert config.prompt_vars["output_dir"] == str(args.output_dir)
    assert config.prompt_vars["skills"] is True
    assert config.prompt_vars["recipe_tag"] == config.recipe_tag


def test_parse_config_rejects_a_missing_instruction(tmp_path):
    args = _args(tmp_path)
    args.instruction_file = tmp_path / "missing.md"

    with pytest.raises(FileNotFoundError):
        parse_run_config(args)


def test_exploration_is_rejected_for_efe_evaluation(tmp_path):
    args = _args(tmp_path)
    args.explore = True

    with pytest.raises(ValueError, match="does not support --explore"):
        _validate_args(args)


def test_memory_repo_is_rejected_because_efe_prepares_its_own_memory(tmp_path):
    args = _args(tmp_path)
    args.memory_repo = "org/dataset"

    with pytest.raises(ValueError, match="--memory-repo is not supported"):
        _validate_args(args)


def test_toolkit_is_built_from_the_configured_memory_and_skills(tmp_path):
    init_output_dir(tmp_path)
    config = parse_run_config(_args(tmp_path))
    (tmp_path / "memory").mkdir()
    config.prompt_vars["memory_dir"] = str(tmp_path / "memory")
    config.prompt_vars["skills"] = False

    toolkit = get_toolkit(runtime_kwargs={"client": FakeEfeClient()}, dashboard_events=NullDashboardEventSink(), config=config)

    assert isinstance(toolkit, EfeToolkit)
    names = [declaration.name for declaration in toolkit.list_tools()]
    assert "efe_submit" in names
    assert "move_to_pose" not in names


def test_prompt_variables_follow_the_connected_task_capabilities(tmp_path):
    args = _args(tmp_path)
    config = parse_run_config(args)

    default = _prepare_prompt_vars(args, config, {"client": FakeEfeClient()})
    assert default == {"skills": True, "reset": False, "end_episode": False, "restricted_shell": False}

    spec = {**copy.deepcopy(SPEC), "budget": {"reset": 2}, "success_signal": "hidden"}
    granted = _prepare_prompt_vars(args, config, {"client": FakeEfeClient(spec)})
    assert granted == {"skills": True, "reset": True, "end_episode": True, "restricted_shell": False}

    config.prompt_vars["skills"] = False
    disabled = _prepare_prompt_vars(args, config, {"client": FakeEfeClient()})
    assert disabled["skills"] is False


@pytest.mark.parametrize(
    ("planner", "sandbox", "restricted"),
    [("codex", "read-only", True), ("codex", "workspace-write", True), ("codex", "full-access", False), ("api", "read-only", False)],
)
def test_restricted_shell_follows_the_codex_sandbox(tmp_path, planner, sandbox, restricted):
    args = _args(tmp_path)
    args.planner = planner
    args.codex_sandbox = sandbox
    config = parse_run_config(args)

    variables = _prepare_prompt_vars(args, config, {"client": FakeEfeClient()})

    assert variables["restricted_shell"] is restricted


def test_prompt_variables_fall_back_when_the_layout_is_unsupported(tmp_path):
    args = _args(tmp_path)
    config = parse_run_config(args)
    spec = {**copy.deepcopy(SPEC), "kinematics": {}}

    variables = _prepare_prompt_vars(args, config, {"client": FakeEfeClient(spec)})

    assert variables["skills"] is False


@pytest.mark.parametrize(
    ("spec_changes", "cli_args", "skills_available", "shell_restricted"),
    [
        ({}, [], True, False),
        ({"budget": {"reset": 2}, "success_signal": "hidden"}, [], True, False),
        ({"kinematics": {}}, [], False, False),
        ({}, ["--efe-no-skills"], False, False),
        ({}, ["--planner", "codex", "--codex-sandbox", "read-only"], True, True),
    ],
)
def test_generic_cli_renders_the_tools_the_session_registers(tmp_path, monkeypatch, spec_changes, cli_args, skills_available, shell_restricted):
    from harnessvla.cli import run_planner_session as cli

    instruction = tmp_path / "task" / "instruction.md"
    instruction.parent.mkdir(parents=True)
    instruction.write_text("Pick up the tube.\n", encoding="utf-8")
    client = FakeEfeClient({**copy.deepcopy(SPEC), **spec_changes})
    captured: dict[str, object] = {}

    class CapturingPlanner:
        def solve(self, *, system_prompt, user_message, toolkit, max_turns, **kwargs):
            captured["system_prompt"] = system_prompt
            captured["tools"] = [declaration.name for declaration in toolkit.list_tools()]
            return PlannerResult(stats={})

    robot_spec = replace(get_robot_spec(), init_runtime=lambda *args: ([], {"client": client}))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(cli, "build_planner", lambda *args, **kwargs: CapturingPlanner())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "harnessvla",
            "--robot",
            "efe",
            "--instruction-file",
            str(instruction),
            "--workdir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "logs"),
            "--memory-profile",
            "local",
            "--memory-dir",
            str(tmp_path / "memory"),
            *cli_args,
        ],
    )

    assert cli.main() == 0

    tools = captured["tools"]
    prompt = captured["system_prompt"]
    assert ("efe_submit" in tools) is (not skills_available)
    assert ("move_to_pose" in tools) is skills_available
    assert ("efe_submit" in prompt) is (not skills_available)
    assert ("move_to_pose" in prompt) is skills_available
    assert ("efe_reset" in prompt) is ("efe_reset" in tools)
    assert ("efe_end_episode" in prompt) is ("efe_end_episode" in tools)
    assert ("efe_reset" in prompt) is (client.reset_budget > 0)
    assert ("efe_end_episode" in prompt) is client.success_hidden
    assert ("Shell commands have no network access" in prompt) is shell_restricted
