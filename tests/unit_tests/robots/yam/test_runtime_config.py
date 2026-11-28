# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证设备、模型和服务的配置。"""

import sys
from types import SimpleNamespace
import pytest
import yaml
from environments.real_world.yam.robot_connection_and_control import load_robot_settings as runtime_config
from environments.real_world.yam.robot_connection_and_control.robot_command_server import YamEnvFacade


def test_yaml_combines_hardware_with_cli_task(tmp_path):
    raw = runtime_config.load_mapping()
    assert not raw["reset"]["enabled"] and not raw["park_on_close"]["enabled"]
    assert [camera["name"] for camera in raw["cameras"]] == ["top", "left", "right"]
    raw["park_on_close"].update(enabled=True, left_qpos=[0.0] * 6 + [1.0], right_qpos=[0.0] * 6 + [1.0])
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = runtime_config.load_config(path, task_id=1, task_language="Place the cube", seed=7, max_episode_steps=42)
    assert config["task_language"] == "Place the cube"
    assert (config["seed"], config["max_episode_steps"]) == (7, 42)
    assert config["robot"] == raw["robot"]
    assert "control" not in config
    assert config["max_joint_delta_per_step"] == raw["control"]["max_joint_delta_per_step"]
    runtime_config.validate_site_poses(config)


@pytest.mark.parametrize("update,error", [({"task_id": 2}, "task fields must come from CLI"), ({"feedback_timeout_s": 99}, "duplicate top-level")])
def test_yaml_rejects_ambiguous_fields(tmp_path, update, error):
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump({**runtime_config.load_mapping(), **update}))
    with pytest.raises(ValueError, match=error):
        runtime_config.load_config(path, task_id=1)
    with pytest.raises(ValueError, match="must be a YAML file"):
        runtime_config.load_mapping(tmp_path / "robot.json")


@pytest.mark.parametrize("task", [0, 1, 2])
@pytest.mark.parametrize("mode", ["primitives", "vla"])
def test_env_and_agent_share_default_instruction(task, mode):
    from environments.real_world.yam.manual_control.run_manual_diagnostics import build_parser
    from environments.real_world.yam.register_robot_environment import parse_run_config
    from environments.real_world.yam.robot_tasks.robot_task_descriptions import task_instructions

    command_line_options = build_parser().parse_args(["--mode", mode, "--task-id", str(task), "--env-endpoint", "socket://localhost:8110"])
    assert (
        runtime_config.load_config(task_id=task)["task_language"]
        == parse_run_config(command_line_options).prompt_vars["instruction"]
        == task_instructions[task]
    )


@pytest.mark.parametrize("task_id", [0, 1, 2])
def test_numeric_dashboard_task_reaches_env_and_agent(tmp_path, task_id):
    import argparse
    from environments.real_world.yam.register_robot_environment import add_robot_arguments, parse_run_config, yam_dashboard_spec
    from environments.real_world.yam.robot_tasks.robot_task_descriptions import task_instructions
    from harnessvla.dashboard.dashboard_runtime_state import DashboardState

    state = DashboardState(output_dir=tmp_path, dashboard_spec=yam_dashboard_spec)
    state.shared_services_ready()
    state.submit_input(f"/harnessvla-task {task_id} 7")
    claimed = state.wait_for_task(timeout=0)
    assert claimed is not None and claimed.request == {"task_id": task_id, "seed": 7}
    argument_parser = argparse.ArgumentParser()
    add_robot_arguments(argument_parser, use_dashboard=True)
    command_line_options = argument_parser.parse_args(["--without-vla"])
    vars(command_line_options).update(claimed.request)
    config = parse_run_config(command_line_options)
    env_config = runtime_config.load_config(task_id=task_id, seed=7)
    facade = YamEnvFacade(SimpleNamespace(task_id=env_config["task_id"]))
    assert facade.get_env_meta()["task_id"] == config.task_desc["task_id"] == task_id
    assert config.prompt_vars["instruction"] == env_config["task_language"] == task_instructions[task_id]
    assert config.recipe_tag.startswith(f"yam_t{task_id}_s7_")
    with pytest.raises(ValueError):
        state.submit_input("/harnessvla-task 3 7")


def test_task_zero_does_not_connect_or_expose_vla(env, receipt, tmp_path, monkeypatch):
    import argparse
    from environments.real_world.yam import register_robot_environment as robot_spec
    from environments.real_world.yam.robot_connection_and_control.robot_action_and_state_formats import env_runtime_contract
    from environments.real_world.yam.robot_connection_and_control.robot_command_client import YamEnvClient
    from environments.real_world.yam.robot_tasks.robot_task_descriptions import task_instructions
    from harnessvla.dashboard.dashboard_events import NullDashboardEventSink

    argument_parser = argparse.ArgumentParser()
    robot_spec.add_robot_arguments(argument_parser, use_dashboard=False)
    args = argument_parser.parse_args(["--task-id", "0", "--env-endpoint", "socket://unused:8110", "--am-endpoint", "socket://unused:8220"])
    args.memory_dir = str(tmp_path / "memory")
    args.output_dir = str(tmp_path / "output")
    monkeypatch.setattr("harnessvla.utils.run_logging._output_dir", tmp_path / "output")
    config = robot_spec.parse_run_config(args)
    assert config.prompt_vars["vla_enabled"] is False
    monkeypatch.setattr(robot_spec, "make_rpc_client", lambda _: pytest.fail("task 0 must not connect VLA"))
    assert robot_spec.initialize_robot_runtime(args, tmp_path, NullDashboardEventSink(), {"vla"}) == ([], {})

    env.task_id = 0
    env.task_language = task_instructions[0]
    metadata = env_runtime_contract(task_id=0, seed=12, max_episode_steps=100)
    facade = YamEnvFacade(env, metadata=metadata)

    class RPC:
        def call(self, method, args=(), kwargs=None, *, timeout_s=None):
            return facade._dispatch(method, args, kwargs or {})

    yam_env_client = YamEnvClient(RPC(), expected_meta=metadata)
    receipt("ready")
    yam_env_client.reset()
    toolkit = robot_spec.get_toolkit(
        runtime_kwargs={"env": yam_env_client, "model": object()}, dashboard_events=NullDashboardEventSink(), config=config, state_output_dir=tmp_path / "state"
    )
    try:
        names = {tool.name for tool in toolkit.list_tools()}
        assert "move_to" in names and "pi05_act" not in names
        assert not env._runtime.commands
    finally:
        toolkit.close()


@pytest.mark.parametrize("joint", [None, float("nan"), 100.0])
def test_invalid_park_pose_is_rejected_before_hardware(tmp_path, monkeypatch, joint):
    from environments.real_world.yam.robot_connection_and_control import arm_control_environment
    from environments.real_world.yam.robot_connection_and_control import robot_command_server as env_server

    raw = runtime_config.load_mapping()
    raw["park_on_close"].update(enabled=True, left_qpos=None if joint is None else [joint] + [0.0] * 5 + [1.0], right_qpos=[0.0] * 6 + [1.0])
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(arm_control_environment, "YamAgentEnv", lambda _: pytest.fail("must not initialize hardware"))
    monkeypatch.setattr(sys, "argv", ["env_server", "--robot-config", str(path), "--task-id", "1"])
    with pytest.raises(SystemExit) as error:
        env_server.main()
    assert error.value.code == 2


def test_env_rpc_session_stop_and_failed_shutdown():
    events = []

    def close():
        events.append("close")
        if events.count("close") == 1:
            raise RuntimeError("park failed")

    facade = YamEnvFacade(SimpleNamespace(task_id=1, get_task_language=lambda: "probe", close=close, request_stop=lambda: events.append("stop")))
    assert facade._dispatch("healthz", (), {}, session_id="probe") == {"status": "ok"}
    assert facade._dispatch("env.request_stop", (), {}, session_id="probe") == {"stop_requested": True, "hold_confirmed": False}
    assert events == ["stop"]
    with pytest.raises(RuntimeError, match="park failed"):
        facade._dispatch("shutdown", (), {}, session_id="probe")
    assert not facade._shutdown_event.is_set()
    assert facade._dispatch("healthz", (), {}, session_id="probe") == {"status": "ok"}
    assert facade._dispatch("shutdown", (), {}, session_id="probe") == {"ok": True}
    assert facade._shutdown_event.is_set()
