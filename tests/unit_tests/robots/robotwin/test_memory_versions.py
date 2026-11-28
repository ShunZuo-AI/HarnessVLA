# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证动作模型与经验库版本的匹配。

RoboTwin corpus overrides through shared CLI/Dashboard preparation."""

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import huggingface_hub
import pytest
from environments.simulation.robotwin.register_robot_environment import get_robot_spec
from environments.simulation.robotwin.task_memory import prepare_task_memory as memory
from harnessvla.memory.prepare_run_memory import prepare_run_memory


def args_for(**overrides):
    return Namespace(
        **(
            {
                "planner": "codex",
                "model": "gpt-6-astra",
                "memory_profile": "hf",
                "memory_repo": None,
                "memory_version": "auto",
                "memory_dir": None,
                "explore": False,
            }
            | overrides
        )
    )


def test_default_keeps_existing_corpus(tmp_path, monkeypatch):
    root = tmp_path / "robotwin"
    sync = Mock(return_value=root)
    monkeypatch.setattr(memory.MemoryManager, "sync", sync)
    args = args_for()
    config = SimpleNamespace(prompt_vars={})
    prepare_run_memory(args, get_robot_spec(), config)
    sync.assert_called_once_with(remote_repo="RLinf/RPent-memory")
    assert config.prompt_vars["memory_dir"] == args.memory_dir == str(root)


@pytest.mark.parametrize("version", ["auto", "Astra_reference"])
def test_explicit_source_binds_selected_subtree(tmp_path, monkeypatch, version):
    monkeypatch.setenv("HARNESSVLA_REPO_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("HARNESSVLA_MEMORY_HF_REPO", "ignored/repo")
    snapshot = tmp_path / "hub" / ("a" * 40)
    prefix = "robotwin" if version == "auto" else f"robotwin/{version}"
    corpus = snapshot / prefix
    corpus.mkdir(parents=True)
    (corpus / "MEMORY.md").write_text("selected reference")
    fetch = Mock(return_value=str(snapshot))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    args = args_for(memory_repo="owner/custom@release/v2", memory_version=version)
    config = SimpleNamespace(prompt_vars={})
    prepare_run_memory(args, get_robot_spec(), config)
    from pathlib import Path

    root = Path(config.prompt_vars["memory_dir"])
    assert args.memory_dir == str(root)
    assert (root / "MEMORY.md").read_text() == "selected reference"
    assert fetch.call_args.kwargs["repo_id"] == "owner/custom"
    assert fetch.call_args.kwargs["revision"] == "release/v2"
    assert fetch.call_args.kwargs["allow_patterns"] == [f"{prefix}/**"]


@pytest.mark.parametrize("explore", [False, True])
def test_local_memory_is_unchanged(tmp_path, monkeypatch, explore):
    fetch = Mock()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    args = args_for(memory_profile="local", explore=explore, memory_dir=str(tmp_path))
    config = SimpleNamespace(prompt_vars={"memory_dir": str(tmp_path)})
    prepare_run_memory(args, get_robot_spec(), config)
    fetch.assert_not_called()
    assert config.prompt_vars == {"memory_dir": str(tmp_path)}
    args.memory_version = "Astra_reference"
    with pytest.raises(ValueError, match="requires --memory-profile hf"):
        prepare_run_memory(args, get_robot_spec(), config)


@pytest.mark.parametrize("dashboard", [False, True])
def test_cli_and_dashboard_accept_explicit_version(dashboard):
    from harnessvla.cli.run_planner_session import build_argument_parser

    argument_parser = build_argument_parser()
    get_robot_spec().add_cli_args(argument_parser, use_dashboard=dashboard)
    task = ["--dashboard"] if dashboard else ["--task-name", "beat_block_hammer", "--seed", "1"]
    command_line_options = argument_parser.parse_args(["--robot", "robotwin", *task, "--memory-version", "Astra_reference"])
    assert command_line_options.memory_version == "Astra_reference"


def test_wam_skips_hf_preparation(monkeypatch):
    from harnessvla.cli.run_planner_session import build_argument_parser

    monkeypatch.delenv("LINGBOT_MODEL_PATH", raising=False)
    sync, fetch = Mock(), Mock()
    monkeypatch.setattr(memory.MemoryManager, "sync", sync)
    monkeypatch.setattr(memory, "cache_robot_memory_dataset", fetch)
    robot_spec = get_robot_spec()
    argument_parser = build_argument_parser()
    robot_spec.add_cli_args(argument_parser, use_dashboard=False)
    command_line_options = argument_parser.parse_args([
        "--robot",
        "robotwin",
        "--task-name",
        "beat_block_hammer",
        "--seed",
        "1",
        "--am-backend",
        "fast-wam",
        "--am-endpoint",
        "http://localhost:8117",
        "--memory-profile",
        "local",
    ])
    robot_spec.validate_args(command_line_options)
    config = robot_spec.parse_config(command_line_options)
    prepare_run_memory(command_line_options, robot_spec, config)
    assert Path(config.prompt_vars["memory_dir"]).name == "fast-wam"
    assert command_line_options.memory_dir is None
    sync.assert_not_called()
    fetch.assert_not_called()
