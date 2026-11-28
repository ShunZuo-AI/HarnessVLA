# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证RoboDojo π0.5 的编码、关节顺序、预测校验、工具注册与工作进程配置。

Pi0.5 native joint mapping, toolkit execution and worker deployment."""

import argparse
from types import SimpleNamespace
import numpy as np
import pytest
from environments.simulation.robodojo import register_robot_environment as robot_spec
from environments.simulation.robodojo.action_models.pi05_client import RoboDojoPi05Client
from harnessvla.robots.components.am_runtime import select_am


def arguments(*flags):
    argument_parser = argparse.ArgumentParser()
    robot_spec.get_robot_spec().add_cli_args(argument_parser, False)
    return argument_parser.parse_args(["--task", "stack_blocks", "--am-backend", "pi05", *flags])


def test_pi05_prediction_preserves_joint_order_and_latest_observation(fake_env):
    environment = fake_env(limit=100)
    requests = []
    actions = np.arange(700, dtype=np.float32).reshape(1, 50, 14)

    def predict(method, *, args, **kwargs):
        assert method == "vla.predict"
        requests.append(args[0])
        return actions

    policy = RoboDojoPi05Client(SimpleNamespace(call=predict))
    native = policy.infer(environment.get_obs(), "stack the visible blocks")
    assert len(native) == 10
    np.testing.assert_array_equal(native[0]["left_arm_joint_state"], actions[0, 0, :6])
    np.testing.assert_array_equal(native[0]["right_arm_joint_state"], actions[0, 0, 6:12])
    np.testing.assert_array_equal(native[0]["left_ee_joint_state"], [12])
    np.testing.assert_array_equal(native[0]["right_ee_joint_state"], [13])
    assert requests[0]["states"].shape == (1, 14)
    assert requests[0]["task_descriptions"] == ["stack the visible blocks"]
    assert requests[0]["main_images"].shape == (1, 2, 2, 3)
    assert requests[0]["wrist_images"].shape == requests[0]["extra_view_images"].shape


@pytest.mark.parametrize("shape", [(1, 10, 14), (1, 50, 16), (1, 50, 14)])
def test_invalid_full_prediction_is_rejected_before_motion(fake_env, shape):
    actions = np.zeros(shape)
    if shape == (1, 50, 14):
        actions[0, -1, -1] = np.nan
    policy = RoboDojoPi05Client(SimpleNamespace(call=lambda *a, **k: actions))
    environment = fake_env(limit=100)
    with pytest.raises(ValueError, match="finite actions"):
        policy.infer(environment.get_obs(), "stack blocks")
    assert environment.frame == 0


def test_pi05_tool_replans_and_obeys_episode_budget(fake_env, tmp_path, monkeypatch):
    from environments.simulation.robodojo.planner_prompts.build_planner_prompts import system_prompt, user_prompt
    from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit
    from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
    from harnessvla.memory import MemoryManager
    from harnessvla.planner_prompts.format_prompt_sections import format_prompt
    from harnessvla.utils import run_logging as logging

    monkeypatch.setattr(logging, "_output_dir", tmp_path)
    env = fake_env(limit=15)
    seen = []

    def predict(method, *, args, **kwargs):
        seen.append(args[0])
        actions = np.zeros((1, 50, 14), dtype=np.float32)
        actions[0, :, 0] = np.arange(env.frame + 1, env.frame + 51)
        return actions

    policy = RoboDojoPi05Client(SimpleNamespace(call=predict))
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": env, "vla_client": policy, "vla_backend": "pi05"},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path / "states",
    )
    try:
        assert "pi05_act" in toolkit._tools
        assert not {"vpp2_act", "awomo05_act"} & toolkit._tools.keys()
        variables = {
            "vla_backend": "pi05",
            "task": "stack_blocks",
            "seed": 0,
            "layout": 0,
            "env_cfg_type": "arx_x5",
            "output_dir": str(tmp_path),
            "task_summary": "Visible blocks",
            "recipe_tag": "stack_blocks",
            "reference_tag": "stack_blocks_s0_l0",
            "memory_dir": str(toolkit.memory.root),
        }
        prompt = format_prompt(system_prompt(variables), variables=variables)
        prompt += format_prompt(user_prompt(variables), variables=variables)
        assert "pi05_act" in prompt
        assert "vpp2_act" not in prompt and "awomo05_act" not in prompt
        result = toolkit.execute_tool("pi05_act", {"instruction": "stack blocks", "chunks": 2})
        data = result.data["log"]["result"]
        assert data["executed_actions"] == env.frame == 15
        assert data["stop_reason"] == "budget_exhausted"
        assert not data["completed"]
        assert len(seen) == 2
        assert np.all(seen[0]["main_images"] == 0)
        assert np.all(seen[1]["main_images"] == 10)
        assert len(toolkit.execute_tool("view_env_state", {}).images) == 3
    finally:
        toolkit.close()


def test_pi05_worker_uses_shared_server_and_normalization_options(tmp_path, monkeypatch):
    spawned = []

    class Worker:
        def start(self):
            pass

        def stop(self):
            pass

    def daemon(**kwargs):
        spawned.append(kwargs)
        return Worker()

    monkeypatch.setattr("harnessvla.robots.components.am_runtime.ProcessDaemon", daemon)
    monkeypatch.setattr(robot_spec, "make_rpc_client", lambda *a, **k: object())
    args = arguments("--am-checkpoint", str(tmp_path), "--pi05-repo-id", "RoboDojo/arx_x5")
    robot_spec._validate_args(args)
    assert select_am(args, "robodojo").backend == "pi05"
    robot_spec.spawn_model_server(args, tmp_path, rpc_options={})
    cmd = spawned[0]["cmd"]
    assert "harnessvla.robots.components.pi05_vla_server" in cmd
    assert cmd[cmd.index("--embodiment") + 1] == "robodojo"
    assert cmd[cmd.index("--transport") + 1] == "socket"
    assert cmd[cmd.index("--repo-id") + 1] == "RoboDojo/arx_x5"
    with pytest.raises(ValueError, match="joint actions"):
        robot_spec._validate_args(arguments("--action-type", "ee"))


def test_official_nnx_parameter_values_are_unwrapped_without_changing_arrays():
    from environments.simulation.robodojo.action_models.convert_pi05 import unwrap_values

    array = np.arange(6).reshape(2, 3)
    tree = {"PaliGemma": {"img": {"kernel": {"value": array}}}, "plain": array}
    restored = unwrap_values(tree)
    assert restored["PaliGemma"]["img"]["kernel"] is array
    assert restored["plain"] is array
    assert unwrap_values({"value": array, "metadata": 1})["metadata"] == 1
