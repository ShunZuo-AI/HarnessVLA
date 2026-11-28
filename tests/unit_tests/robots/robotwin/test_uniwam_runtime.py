# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证UniWAM 的运行配置。

UniWAM selection and worker ownership through the shared AM runtime."""

from argparse import ArgumentParser
from types import SimpleNamespace
import pytest
from environments.simulation.robotwin import register_robot_environment as robot_spec
from environments.simulation.robotwin.action_models.wam_client import RoboTwinWAMClient
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.robots.components import am_runtime
from harnessvla.robots.components.uniwam.adapter import make_adapter


def arguments(*extra):
    argument_parser = ArgumentParser()
    robot_spec.add_robot_arguments(argument_parser, False)
    return argument_parser.parse_args(["--task-name", "beat_block_hammer", "--seed", "7", *extra])


def test_backend_default_and_checkpoint_environment_are_separate(monkeypatch):
    monkeypatch.setenv("LINGBOT_MODEL_PATH", "/lingbot")
    args = arguments()
    assert args.am_backend == "lingbot"
    assert am_runtime.select_am(args, "robotwin").checkpoint == "/lingbot"
    with pytest.raises(ValueError, match="am-checkpoint"):
        am_runtime.select_am(arguments("--am-backend", "uniwam"), "robotwin")


def test_uniwam_external_endpoint_needs_no_local_model_paths(monkeypatch, tmp_path):
    meta, _ = make_adapter("robotwin", "external")
    rpc_client = SimpleNamespace(call=lambda *a, **kw: meta, close=lambda: None)
    monkeypatch.setattr(am_runtime, "make_rpc_client", lambda *a, **kw: rpc_client)
    monkeypatch.setattr(robot_spec, "try_wait_server", lambda *args, post_fn: post_fn())
    owned, runtime = robot_spec.initialize_robot_runtime(
        arguments("--vla-backend", "uniwam", "--vla-endpoint", "http://localhost:1234"), tmp_path, NullDashboardEventSink(), {"wam"}
    )
    assert owned == []
    assert isinstance(runtime["model"], RoboTwinWAMClient)
    assert runtime["policy_backend"] == "uniwam"
    assert runtime["policy_kind"] == "wam"


def test_failed_uniwam_start_cleans_up_owned_environment(monkeypatch, tmp_path):
    stopped = []
    env = SimpleNamespace(stop=lambda: stopped.append("env"))
    monkeypatch.setattr(robot_spec, "start_environment_server", lambda *a: (env, object()))

    def fail(*args):
        raise RuntimeError("worker start failed")

    monkeypatch.setattr(robot_spec, "start_wam_service", fail)
    with pytest.raises(RuntimeError, match="worker start failed"):
        robot_spec.initialize_robot_runtime(
            arguments("--am-backend", "uniwam", "--am-endpoint", "http://localhost:1234"), tmp_path, NullDashboardEventSink(), None
        )
    assert stopped == ["env"]


@pytest.mark.parametrize("explore", [False, True])
def test_uniwam_preserves_exploration_and_memory(explore):
    args = arguments("--am-backend", "uniwam", "--am-endpoint", "http://localhost:1234")
    args.explore = explore
    args.output_dir = None
    args.memory_dir = None
    args.memory_profile = "local" if explore else "hf"
    config = robot_spec.parse_run_config(args)
    assert config.prompt_vars["policy_backend"] == "uniwam"
    assert config.prompt_vars["mode"] == ("explore" if explore else "eval")
    assert config.prompt_vars["memory_profile"] == args.memory_profile
