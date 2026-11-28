# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证原生动作规格生成的工具。"""

from __future__ import annotations
import importlib
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from harnessvla.action_models.action_spec import box_action_spec
from harnessvla.cli.run_planner_session import build_argument_parser
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.environment_runtime.discover_robot_environments import environment_modules
from harnessvla.tools import ToolResult
from harnessvla.tools.direct_action import direct_action_tool
from harnessvla.utils import substitute_template_variables as templates


@pytest.fixture(params=["libero", "robocasa", "robotwin"])
def robot(request):
    return request.param


def make_primitive(robot, action_size=None):
    """保留真实原语和环境客户端，仅替换 RPC 与渲染。"""
    client_module = importlib.import_module(f"{environment_modules()[robot]}.robot_connection_and_control.robot_command_client")
    class_name = {"libero": "Libero", "robocasa": "RoboCasa", "robotwin": "RoboTwin"}[robot]
    client_cls = getattr(client_module, class_name + "EnvClient")
    env = client_cls.__new__(client_cls)
    observation = {"states": np.zeros(8), "main_images": np.zeros((2, 2, 3), dtype=np.uint8)}
    info = {"executed_actions": 1, "episode_status": {"eval_success": False, "take_action_cnt": 1, "step_lim": 100, "actual_seed": 0}}
    step_result = (observation, 0.0, False, info) if robot == "robocasa" else (observation, 0.0, False, False, info)
    size = action_size or {"libero": 7, "robocasa": 12, "robotwin": 14}[robot]
    specifications = {"default": box_action_spec([-1] * size, [1] * size, "Test environment controls")}
    if robot == "robotwin":
        specifications = {
            "qpos": box_action_spec([-np.inf] * size, [np.inf] * size, "Test joint controls"),
            "ee": box_action_spec([-np.inf] * 16, [np.inf] * 16, "Test pose controls"),
        }

    def call(method, **kwargs):
        if robot == "robotwin":
            if method == "env.get_env_meta":
                return {"seed": 0}
            if method == "env.reset":
                return observation, {**info, "instruction": "test task"}
        return specifications if method == "env.get_action_spec" else step_result

    env._client = SimpleNamespace(call=Mock(side_effect=call))
    if robot == "robotwin":
        env = client_cls(env._client, expected_meta={"seed": 0})
    env.last_obs = observation
    env.last_reset_info = {}
    if robot != "robocasa":
        env.terminated = env.truncated = False
    if robot == "libero":
        from environments.simulation.libero.planner_tools.arm_actions_and_observations import LiberoPrimitives

        primitive = LiberoPrimitives(env, None, None, lambda: None)
    elif robot == "robocasa":
        from environments.simulation.robocasa.planner_tools.robot_action_primitives import RoboCasaPrimitives

        primitive = RoboCasaPrimitives.__new__(RoboCasaPrimitives)
        primitive.env = env
        primitive._check_cancelled = lambda: None
        primitive._vla_desync = False
        env.render_camera = lambda **kwargs: observation["main_images"]
    else:
        from environments.simulation.robotwin.planner_tools.robot_action_primitives import RoboTwinPrimitives

        primitive = RoboTwinPrimitives(env=env, model=None, seed=0, check_cancelled=lambda: None)
    primitive.start_recording()
    return primitive


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_factory_gates_tool_and_preserves_action_records(robot, enabled, monkeypatch, tmp_path):
    module = importlib.import_module(f"{environment_modules()[robot]}.planner_tools.planner_tool_registration")
    spec = importlib.import_module(f"{environment_modules()[robot]}.register_robot_environment")
    class_name = {"libero": "Libero", "robocasa": "RoboCasa", "robotwin": "RoboTwin"}[robot]
    toolkit_cls = getattr(module, class_name + "Toolkit")
    primitive = make_primitive(robot)
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "MEMORY.md").write_text("Offline corpus")
    if robot == "robocasa":
        (tmp_path / "memory" / "global").mkdir()
        (tmp_path / "memory" / "global" / "GLOBAL_MEMORY.md").write_text("# Offline global memory\n")
    monkeypatch.setattr(templates, "get_output_dir", lambda: tmp_path)
    monkeypatch.setattr(module, "get_output_dir", lambda: tmp_path)
    if robot == "robotwin":
        monkeypatch.setattr(module, "RoboTwinPrimitives", lambda **kwargs: primitive)
    else:
        monkeypatch.setattr(toolkit_cls, "init_primitives", lambda self, **kwargs: setattr(self, "_primitives", primitive))

    def capture(self, *, command, result, elapsed_s):
        with self.state.record_step(state={}, command=command, result=result, elapsed_s=elapsed_s):
            pass
        return ToolResult(data=result)

    monkeypatch.setattr(toolkit_cls, "get_env_state", capture)
    argument_parser = build_argument_parser()
    spec.add_robot_arguments(argument_parser, use_dashboard=False)
    args = ["--robot", robot, "--seed", "0", "--memory-profile", "local", "--output-dir", str(tmp_path), "--memory-dir", str(tmp_path / "memory")]
    args += ["--suite", "libero_spatial", "--task", "0"] if robot == "libero" else ["--task-name", "OpenDrawer" if robot == "robocasa" else "test_task"]
    if enabled:
        args.append("--enable-direct-action")
    config = spec.parse_run_config(argument_parser.parse_args(args))
    toolkit = spec.get_toolkit(runtime_kwargs={"env": primitive.env} if robot == "robotwin" else {}, dashboard_events=NullDashboardEventSink(), config=config)
    names = {definition.name for definition in toolkit.list_tools()}
    assert ("execute_action" in names) == enabled
    assert "move_to" in names
    assert {"libero": "pi0_pick", "robocasa": "rldx_skill", "robotwin": "lingbot_act"}[robot] in names
    values = [0.1] * {"libero": 7, "robocasa": 12, "robotwin": 14}[robot]
    result = toolkit.execute_tool("execute_action", {"values": values}).data
    if not enabled:
        assert "unknown tool" in result["error"]
        assert all(call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list)
        return
    assert "error" not in result
    call = primitive.env._client.call.call_args
    assert call.args[0] == "env.step"
    np.testing.assert_array_equal(call.kwargs["args"][0], values)
    assert primitive.env.last_obs["main_images"].shape == (2, 2, 3)
    assert primitive.recorded_frame_count() == 1
    assert toolkit.state.latest_record().command == {"action": "execute_action", "values": values}
    if robot == "libero":
        assert primitive._last_obs is primitive.env.last_obs
    elif robot == "robocasa":
        assert primitive._vla_desync is True
    else:
        assert primitive.native_actions == 1
        assert primitive.policy_actions == 0


@pytest.mark.parametrize("invalid", [[], [float("nan")], [float("inf")], [[0.0]]])
def test_invalid_action_never_reaches_environment(robot, invalid):
    primitive = make_primitive(robot)
    dim = {"libero": 7, "robocasa": 12, "robotwin": 14}[robot]
    values = invalid * dim
    with pytest.raises(ValueError):
        primitive.execute_action(values)
    assert all(call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list)


@pytest.mark.parametrize("robot", ["libero", "robocasa"])
def test_out_of_range_controls_are_rejected(robot):
    primitive = make_primitive(robot)
    with pytest.raises(ValueError, match="environment.*bounds"):
        primitive.execute_action([1.1] * (7 if robot == "libero" else 12))
    assert all(call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list)


def test_robotwin_ee_action_is_forwarded_with_its_native_type():
    primitive = make_primitive("robotwin")
    values = [0.1, 0.2, 0.3, 1, 0, 0, 0, 1] * 2
    primitive.execute_action(values, action_type="ee")
    call = primitive.env._client.call.call_args
    np.testing.assert_array_equal(call.kwargs["args"][0], values)
    assert call.kwargs["kwargs"] == {"action_type": "ee"}


def test_robotwin_rejects_wrong_layout_and_terminal_episode():
    primitive = make_primitive("robotwin")
    with pytest.raises(ValueError):
        primitive.execute_action([0] * 14, action_type="ee")
    primitive.env.terminated = True
    with pytest.raises(RuntimeError, match="terminal"):
        primitive.execute_action([0] * 14)
    assert all(call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list)


def test_robocasa_reseeds_vla_after_direct_action():
    primitive = make_primitive("robocasa")
    primitive._rldx = SimpleNamespace(run=Mock(return_value={}))
    primitive.execute_action([0.0] * 12)
    primitive.env.last_obs["language"] = "open drawer"
    kwargs = {
        "base_clip": None,
        "max_chunks": 1,
        "use_prompt": False,
        "prompt": None,
        "force_reset": False,
        "n_action_steps": 1,
        "settle_patience": 1,
        "settle_eps": 0.0,
    }
    primitive.run_rldx_skill(**kwargs)
    assert primitive._rldx.run.call_args.kwargs["force_reset"] is True
    primitive.run_rldx_skill(**kwargs)
    assert primitive._rldx.run.call_args.kwargs["force_reset"] is False


def test_cancelled_direct_action_does_not_step(robot):
    primitive = make_primitive(robot)
    primitive._check_cancelled = Mock(side_effect=RuntimeError("cancelled"))
    with pytest.raises(RuntimeError, match="cancelled"):
        primitive.execute_action([0.0] * {"libero": 7, "robocasa": 12, "robotwin": 14}[robot])
    assert all(call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list)


@pytest.mark.parametrize("robot", ["libero", "robocasa"])
@pytest.mark.parametrize("size", [3, 9, 20])
def test_direct_action_uses_environment_dimensions(robot, size):
    primitive = make_primitive(robot, action_size=size)
    tool = direct_action_tool(primitive.env.action_specs, primitive.execute_action)
    values_schema = tool.input_schema["properties"]["values"]
    assert values_schema["minItems"] == values_schema["maxItems"] == size
    with pytest.raises(ValueError):
        tool.args_schema.model_validate({"values": [0.0] * (size + 1)})
    primitive.execute_action([0.25] * size)
    call = primitive.env._client.call.call_args
    assert call.args[0] == "env.step"
    np.testing.assert_array_equal(call.kwargs["args"][0], [0.25] * size)
    with pytest.raises(ValueError, match=f"{size} finite"):
        primitive.execute_action([0.0] * (size + 1))
    assert sum(c.args[0] == "env.get_action_spec" for c in primitive.env._client.call.call_args_list) == 1


def test_direct_action_uses_per_coordinate_environment_bounds():
    primitive = make_primitive("libero", action_size=3)
    primitive.env.action_specs = {"default": box_action_spec([-2, 0, -np.inf], [2, 5, np.inf], "Custom controller")}
    primitive.execute_action([1.5, 4.0, -10.0])
    with pytest.raises(ValueError, match="environment.*bounds"):
        primitive.execute_action([1.5, -0.1, 0.0])
    assert sum(c.args[0] == "env.step" for c in primitive.env._client.call.call_args_list) == 1
    tool = direct_action_tool(primitive.env.action_specs, primitive.execute_action)
    assert "Custom controller" in tool.description
    assert "Infinity" not in tool.description


def test_tool_action_types_come_from_environment():
    specifications = {"velocity": box_action_spec([-2] * 4, [2] * 4, "Wheel speeds")}
    tool = direct_action_tool(specifications, lambda **kwargs: ToolResult())
    assert tool.input_schema["properties"]["action_type"]["const"] == "velocity"
    assert tool.args_schema.model_validate({"values": [0.0] * 4}).action_type == "velocity"
    with pytest.raises(ValueError):
        tool.args_schema.model_validate({"values": [0.0] * 4, "action_type": "invalid"})
    assert tool.input_schema["properties"]["values"]["minItems"] == 4


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("explore,profile", [(False, "local"), (True, "local"), (False, "hf")])
def test_libero_prompt_matches_direct_action_enablement(enabled, explore, profile, tmp_path):
    from environments.simulation.libero import register_robot_environment as robot_spec

    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "MEMORY.md").write_text("Offline memory")
    argument_parser = build_argument_parser()
    robot_spec.add_robot_arguments(argument_parser, use_dashboard=False)
    command_line_options = argument_parser.parse_args([
        "--robot",
        "libero",
        "--suite",
        "libero_spatial",
        "--task",
        "0",
        "--memory-profile",
        profile,
        "--memory-dir",
        str(memory),
    ])
    if profile == "hf":
        command_line_options.memory_dir = None
    command_line_options.enable_direct_action = enabled
    command_line_options.explore = explore
    config = robot_spec.parse_run_config(command_line_options)
    from environments.simulation.libero.planner_prompts.build_planner_prompts import system_prompt
    from harnessvla.planner_prompts.format_prompt_sections import format_prompt

    variables = {**config.prompt_vars, "output_dir": tmp_path}
    prompt = format_prompt(system_prompt(variables), variables=variables)
    allowed = prompt.split("ALLOWED PRIMITIVES", 1)[1].split(".", 1)[0]
    assert ("`execute_action`" in allowed) is enabled
    assert ("`execute_action`" in prompt) is enabled
    assert ("SINGLE-ATTEMPT MODE" in prompt) is not explore
    assert ("Also allowed: `reset`" in prompt) is explore


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("mode", ["delta", "absolute"])
def test_libero_rpc_describes_active_controller(legacy, mode):
    from environments.simulation.libero.robot_connection_and_control.robot_command_server import LiberoEnvFacade
    from harnessvla.tools.direct_action import direct_action_tool

    low, high = np.array([-2.0] * 6 + [-1.0]), np.array([2.0] * 6 + [1.0])
    arm = {
        "type": "OSC_POSE",
        "input_min": -2,
        "input_max": 2,
        "output_min": [-0.02] * 3 + [-0.25] * 3,
        "output_max": [0.02] * 3 + [0.25] * 3,
        "impedance_mode": "fixed",
        "input_ref_frame": "base",
        "input_type": mode,
        "control_delta": mode == "delta",
    }
    config = {"controller_config": arm} if legacy else {"composite_controller_config": {"body_parts": {"right": arm}}}
    attributes = {"action_spec": (low, high), "robot_configs": [config]}
    worker = SimpleNamespace(env_call=Mock(side_effect=lambda method, args, target: attributes[args[0]]))
    facade = LiberoEnvFacade(SimpleNamespace(env=SimpleNamespace(workers=[worker])), meta={})
    specifications = facade.get_action_spec()
    assert specifications["default"]["low"] == low.tolist()
    assert specifications["default"]["high"] == high.tolist()
    description = direct_action_tool(specifications, lambda **kwargs: ToolResult()).description
    assert "[x, y, z, rx, ry, rz], then gripper" in description
    assert ("world" if legacy else "base") + " reference frame" in description
    assert mode + " control" in description
    assert "axis-angle" in description
    assert "-1 opens, +1 closes" in description
    assert "metres" in description and "radians" in description
    if mode == "delta":
        assert "0.02" in description and "0.25" in description
        assert "normalized" in description
    assert "env.get_action_spec" in facade._readonly_methods


@pytest.mark.parametrize("base_first", [False, True])
def test_robocasa_rpc_describes_active_layout(base_first):
    from environments.simulation.robocasa.robot_connection_and_control.robot_command_server import RoboCasaEnvFacade
    from harnessvla.tools.direct_action import direct_action_tool

    low, high = np.full(12, -1.0), np.full(12, 1.0)
    arm = SimpleNamespace(
        input_type="delta",
        input_ref_frame="base",
        input_min=np.full(6, -1),
        input_max=np.ones(6),
        output_min=np.array([-0.05] * 3 + [-0.5] * 3),
        output_max=np.array([0.05] * 3 + [0.5] * 3),
    )
    torso = SimpleNamespace(input_type="delta", input_min=np.array([-1]), input_max=np.array([1]), output_min=np.array([-0.05]), output_max=np.array([0.05]))
    indexes = {"right": (0, 6), "right_gripper": (6, 7)}
    indexes.update({"base": (7, 10), "torso": (10, 11)} if base_first else {"torso": (7, 8), "base": (8, 11)})
    controller = SimpleNamespace(part_controllers={"right": arm, "torso": torso}, _action_split_indexes=indexes)
    facade = RoboCasaEnvFacade.__new__(RoboCasaEnvFacade)
    facade.env = SimpleNamespace(action_spec=(low, high), robots=[SimpleNamespace(composite_controller=controller)])
    specifications = facade.get_action_spec()
    assert specifications["default"]["low"] == low.tolist()
    assert specifications["default"]["high"] == high.tolist()
    description = direct_action_tool(specifications, lambda **kwargs: ToolResult()).description
    start, end = indexes["base"]
    assert f"values[{start}:{end}]: base [vx, vy, yaw_rate]" in description
    assert "metres/second" in description and "radians/second" in description
    assert "base reference frame" in description and "axis-angle" in description
    assert "values[11]: base_mode; >0" in description
    assert "previous desired pose" in description and "current achieved pose" in description
    assert "-1 opens, +1 closes" in description
