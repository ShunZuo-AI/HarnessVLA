# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证工具注册及执行接口。

Offline contracts for the RoboTwin toolkit."""

from __future__ import annotations
import importlib
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock
import numpy as np
import pytest
from environments.simulation.robotwin.planner_tools import planner_tool_registration as toolkit
from environments.simulation.robotwin.planner_tools.planner_tool_registration import capture_robotwin_call
from environments.simulation.robotwin.planner_tools.robot_action_primitives import RoboTwinPrimitives
from environments.simulation.robotwin.register_robot_environment import env_runtime_contract
from environments.simulation.robotwin.robot_connection_and_control.robot_command_client import RoboTwinEnvClient
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.flywheel.convert_recorded_trajectories import select_vla_segments
from harnessvla.flywheel.read_trajectory_records import iter_trajectories, read_array
from harnessvla.memory import MemoryManager
from harnessvla.session import EnvState, Payload
from harnessvla.session.env_capture import CapturingEnvClient, ToolCallCapture
from harnessvla.tools import Tool, Toolkit, ToolResult
from harnessvla.tools.direct_action import direct_action_tool
from harnessvla.utils import substitute_template_variables as templates
from harnessvla.utils.rpc import RpcError

common_tools = {"read_text_file", "write_text_file", "list_dir", "finish"}

expected_tools = common_tools | {
    "view_env_state",
    "render",
    "sample_world_xyz",
    "query_world_map",
    "lingbot_act",
    "move_to",
    "rotate_wrist",
    "set_gripper",
    "release",
}

primitive_methods = {
    "start_recording",
    "recorded_frame_count",
    "frame_slice",
    "stop_recording",
    "status",
    "finish",
    "lingbot_act",
    "move_to",
    "rotate_wrist",
    "set_gripper",
    "release",
}


class FakeRoboTwinPrimitives:
    instances: list[FakeRoboTwinPrimitives] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.model = kwargs["model"]
        self.status_calls = 0
        self.recording_started = False
        self.env = SimpleNamespace(last_reset_info={"actual_seed": 7})
        type(self).instances.append(self)

    def start_recording(self) -> None:
        self.recording_started = True

    def recorded_frame_count(self) -> int:
        return 0

    def frame_slice(self, start: int) -> list[Any]:
        del start
        return []

    def stop_recording(self) -> list[Any]:
        return []

    def status(self) -> dict[str, Any]:
        self.status_calls += 1
        return {"eval_success": False, "take_action_cnt": 0, "step_lim": 100, "actual_seed": 7}

    def finish(self, *, status: str, summary: str) -> dict[str, Any]:
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})

    @staticmethod
    def _operation(name: str, **kwargs: Any) -> dict[str, Any]:
        return ToolResult(data={"operation": name, "arguments": kwargs})

    def lingbot_act(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("lingbot_act", **kwargs)

    def wam_act(self, **kwargs: Any) -> ToolResult:
        return self._operation("wam_act", **kwargs)

    def move_to(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("move_to", **kwargs)

    def rotate_wrist(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("rotate_wrist", **kwargs)

    def set_gripper(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("set_gripper", **kwargs)

    def release(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("release", **kwargs)


for _attribute, _definition in vars(RoboTwinPrimitives).items():
    if not isinstance(_definition, Tool):
        continue
    setattr(FakeRoboTwinPrimitives, _attribute, _definition.with_handler(getattr(FakeRoboTwinPrimitives, _attribute)))


def _record(step_idx: int = 0) -> SimpleNamespace:
    return SimpleNamespace(step_idx=step_idx, terminated=False)


def _tool_names(robot_toolkit: Toolkit) -> set[str]:
    return {definition.name for definition in robot_toolkit.list_tools()}


def readonly_names(robot_toolkit: Toolkit) -> set[str]:
    return {definition.name for definition in robot_toolkit.list_tools() if definition.readonly}


def test_fake_and_real_implement_toolkit_primitive_protocol() -> None:
    for primitive_type in (RoboTwinPrimitives, FakeRoboTwinPrimitives):
        missing = {name for name in primitive_methods if not callable(getattr(primitive_type, name, None))}
        assert missing == set(), f"{primitive_type.__name__} is missing toolkit methods: {sorted(missing)}"


@pytest.mark.parametrize("policy_kind,policy_backend", [("vla", "lingbot"), ("wam", "fast-wam"), ("wam", "uniwam")])
def test_toolkit_constructs_and_captures_an_initial_observation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, policy_kind: str, policy_backend: str) -> None:
    FakeRoboTwinPrimitives.instances.clear()
    dumped: list[dict[str, Any]] = []
    monkeypatch.setattr(templates, "default_variables", lambda: {"output_dir": "/offline/output"})
    monkeypatch.setattr(toolkit, "RoboTwinPrimitives", FakeRoboTwinPrimitives)
    monkeypatch.setattr(toolkit, "get_output_dir", lambda: tmp_path)
    monkeypatch.setattr(toolkit.RoboTwinToolkit, "_capture_full_observation", lambda self: {"views": {}, "robot_state": {}, "task_language": "offline"})
    monkeypatch.setattr(
        toolkit.tools,
        "dump_observation",
        lambda observation, env_state, status, log: dumped.append({"observation": observation, "status": status, "log": log}) or _record(),
    )
    monkeypatch.setattr(toolkit.tools, "view_env_state", toolkit.tools.view_env_state.with_handler(lambda step=-1, *, state: ToolResult(data={"step": step})))

    model = Mock()
    runtime_kwargs = {"env": object(), "model": model, "seed": 7, "policy_kind": policy_kind, "policy_backend": policy_backend}
    robot_toolkit = toolkit.RoboTwinToolkit(runtime_kwargs=runtime_kwargs, dashboard_events=NullDashboardEventSink(), memory=MemoryManager(tmp_path / "memory"))

    if policy_kind == "wam":
        model.reset.assert_called_once()
        expected = (expected_tools - {"lingbot_act"}) | {"wam_act"}
        common = common_tools
    else:
        model.reset.assert_not_called()
        expected, common = expected_tools, common_tools
    assert _tool_names(robot_toolkit) == expected
    assert readonly_names(robot_toolkit) == common | {"view_env_state", "sample_world_xyz", "query_world_map"}
    assert len(dumped) == 1
    assert dumped[0]["log"] == {"command": {"action": "reset"}, "result": {"actual_seed": 7, "success": True}, "elapsed_s": 0.0}
    primitive = FakeRoboTwinPrimitives.instances[0]
    assert primitive.kwargs["env"].wrapped is runtime_kwargs["env"]
    assert primitive.kwargs["env"].state is robot_toolkit.state
    assert primitive.status_calls == 1
    assert primitive.recording_started is True
    assert callable(primitive.kwargs["check_cancelled"])

    robot_toolkit.get_env_state = lambda *, command, result, elapsed_s: ToolResult(data=dict(result))
    render = robot_toolkit.execute_tool("render", {})
    assert render.data == {"success": True}
    finish = robot_toolkit.execute_tool("finish", {"status": "failure", "summary": "offline"})
    assert finish.data.get("_finish", False) is True


CAMERAS = {"head": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}


class FakeRobotTask:
    def __init__(self):
        self.take_action_cnt = 0
        self.step_lim = 200
        self.ep_num = 7
        self.eval_success = False
        self.success_at = None
        self.fail_at = None
        self.executed = []
        self.observation_reads = 0
        self.reset_count = 0
        self.lock = Lock()
        self.obs = {"observation": {name: {"rgb": np.zeros((2, 2, 3), dtype=np.uint8), "intrinsic_cv": np.eye(3)} for name in CAMERAS.values()}}
        self.robot = SimpleNamespace()
        for arm in ("left", "right"):
            for kind in ("arm_jointState", "arm_real_jointState"):
                setattr(self.robot, f"get_{arm}_{kind}", lambda: [self.take_action_cnt] * 6 + [0.5])
            for kind in ("ee_pose", "tcp_pose"):
                setattr(self.robot, f"get_{arm}_{kind}", lambda: [self.take_action_cnt, 0, 0, 1, 0, 0, 0])
            setattr(self.robot, f"get_{arm}_gripper_val", lambda: 0.5)

    def get_instruction(self):
        return "native instruction"

    def get_obs(self):
        assert self.lock.locked()
        self.observation_reads += 1
        return self.obs

    def take_action(self, action, *, action_type):
        assert self.lock.locked()
        self.executed.append((action.copy(), action_type))
        self.take_action_cnt += 1
        for camera in self.obs["observation"].values():
            camera["rgb"].fill(self.take_action_cnt)
        self.eval_success = self.take_action_cnt == self.success_at
        if self.take_action_cnt == self.fail_at:
            raise RuntimeError("native action failed")


@pytest.fixture
def facade(monkeypatch):
    pytest.importorskip("torch")
    for name, attributes in (
        ("rlinf.envs.sim.robotwin.robotwin_env", {"RoboTwinEnv": object}),
        ("robotwin.assets", {"validate_root": lambda *a: None}),
        ("robotwin.config", {"load_task_config": lambda *a: {}}),
    ):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            stub = ModuleType(name)
            stub.__dict__.update(attributes)
            monkeypatch.setitem(sys.modules, name, stub)
    for name in (
        "environments.simulation.robotwin.robot_connection_and_control.simulated_task_environment",
        "environments.simulation.robotwin.robot_connection_and_control.robot_command_server",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("environments.simulation.robotwin.robot_connection_and_control.robot_command_server")
    task = FakeRobotTask()
    environment = object.__new__(module.RoboTwinAgentEnv)
    slot = SimpleNamespace(task=task, lock=task.lock)
    environment.venv = SimpleNamespace(envs=[slot])
    environment.record_metrics = False
    environment.center_crop = False
    environment.center_and_crop = lambda image, **kw: np.array(image)
    environment._extract_obs_image = lambda obs: obs
    environment._get_camera = lambda *a: None

    def get_obs():
        assert not task.lock.locked()
        with task.lock:
            native = task.get_obs()
            return {"main_images": native["observation"]["head_camera"]["rgb"][None].copy()}

    def reset(**kwargs):
        task.reset_count += 1
        observation = get_obs()
        with task.lock:
            info = {"robot_state": environment._robot_state(slot), "episode_status": environment._episode_status(slot)}
        return observation, info

    environment.venv.get_obs = get_obs
    environment.reset = reset
    yield module.RoboTwinEnvFacade(environment, metadata={"seed": 7, "execution": {"chunk_step_all_frames": True}})
    sys.modules.pop("environments.simulation.robotwin.robot_connection_and_control.robot_command_server", None)
    sys.modules.pop("environments.simulation.robotwin.robot_connection_and_control.simulated_task_environment", None)


@pytest.mark.parametrize(("transport", "all_frames", "stop"), [("socket", True, "success"), ("http", False, "budget")])
def test_chunk_returns_only_executed_steps_with_distinct_observations(facade, make_server_and_client, transport, all_frames, stop):
    task = facade._env.venv.envs[0].task
    if stop == "success":
        task.success_at = 3
    else:
        task.step_lim = 3
    commands = np.arange(80, dtype=np.float64).reshape(5, 16)
    with make_server_and_client(facade, transport) as rpc_client:
        robo_twin_env_client = RoboTwinEnvClient(rpc_client, expected_meta=facade.get_env_meta())
        first = robo_twin_env_client.step(np.zeros(14))
        assert "before_observation" not in first[4]
        assert task.executed[0][1] == "qpos"
        np.testing.assert_array_equal(task.executed[0][0], np.zeros(14))
        reads = task.observation_reads
        obs, rewards, terminated, truncated, info = robo_twin_env_client.chunk_step(commands, action_type="ee", return_all_frames=all_frames)
        assert info["executed_actions"] == 2
        assert info["requested_actions"] == 5
        assert "capture" not in info
        assert ("before_observation" in info) is all_frames
        np.testing.assert_array_equal(rewards, [0, float(stop == "success")])
        np.testing.assert_array_equal(terminated, [False, stop == "success"])
        np.testing.assert_array_equal(truncated, [False, stop == "budget"])
        assert robo_twin_env_client.terminated is (stop == "success")
        assert robo_twin_env_client.truncated is (stop == "budget")
        np.testing.assert_array_equal(robo_twin_env_client.last_obs["main_images"], np.full((2, 2, 3), 3))
        np.testing.assert_array_equal(robo_twin_env_client.last_info["robot_state"]["qpos_target14"], [3] * 6 + [0.5] + [3] * 6 + [0.5])
        assert task.observation_reads - reads == 1 + (info["executed_actions"] + 1 if all_frames else 0)
        if all_frames:
            assert len(obs["frames"]) == 2
    assert task.reset_count == 1
    assert len(task.executed) == 3
    for index, (action, action_type) in enumerate(task.executed[1:]):
        assert action_type == "ee"
        np.testing.assert_array_equal(action, commands[index])
        assert info["per_step"][index]["episode_status"]["take_action_cnt"] == index + 2
    if not all_frames:
        return
    observations = [info["before_observation"], *obs["frames"]]
    for count, observation in enumerate(observations, 1):
        assert observation["task_language"] == "native instruction"
        assert observation["robot_state"]["left_eef_pose"][0] == count
        for camera in observation["observation"].values():
            np.testing.assert_array_equal(camera["rgb"], np.full((2, 2, 3), count))
            np.testing.assert_array_equal(camera["intrinsic_cv"], np.eye(3))


def test_old_frame_format_is_rejected_before_reset(facade, make_server_and_client):
    expected_meta = env_runtime_contract(task_name="beat_block_hammer", task_config="demo_clean", seed=7)
    facade._metadata = deepcopy(expected_meta)
    facade._metadata["execution"].pop("chunk_step_frame_format")
    with make_server_and_client(facade, "socket") as rpc_client:
        with pytest.raises(AssertionError, match="chunk_step_frame_format"):
            RoboTwinEnvClient(rpc_client, expected_meta=expected_meta)
    task = facade._env.venv.envs[0].task
    assert task.reset_count == 0
    assert task.executed == []


@pytest.mark.parametrize(("method", "kwargs"), [("step", {}), ("chunk_step", {"return_all_frames": False}), ("chunk_step", {"return_all_frames": True})])
def test_captured_call_preserves_return_shape_and_cache(facade, make_server_and_client, tmp_path, method, kwargs):
    state = EnvState(tmp_path)
    state.start_task(instruction="native instruction", config=Payload("json", {}))
    planner = state.register_planner(backend="api")
    tool_id = state.register_tool_call(planner_id=planner, name="move", arguments=Payload("json", {}))
    with make_server_and_client(facade, "socket") as rpc_client:
        robo_twin_env_client = RoboTwinEnvClient(rpc_client, expected_meta=facade.get_env_meta())
        environment = CapturingEnvClient(robo_twin_env_client, state, capture_call=partial(capture_robotwin_call, robo_twin_env_client))
        action_count = 1 if method == "step" else 2
        actions = np.arange(action_count * 14, dtype=np.float32).reshape(-1, 14)
        with ToolCallCapture(state, tool_id).bind():
            if method == "step":
                with pytest.raises(ValueError, match="must be a single action"):
                    environment.step(np.zeros((2, 14)))
                assert facade._env.venv.envs[0].task.executed == []
            argument = "action" if method == "step" else "actions"
            result = getattr(environment, method)(**{argument: actions}, **kwargs)
        assert isinstance(result, tuple) and len(result) == 5
        assert "before_observation" not in result[4]
        assert "before_observation" not in robo_twin_env_client.last_info
        assert result[4]["executed_actions"] == len(state.action_records()) == len(facade._env.venv.envs[0].task.executed) == action_count
        if method == "step":
            assert isinstance(result[1], float)
            assert isinstance(result[2], bool)
            assert isinstance(result[3], bool)
        else:
            for signal in result[1:4]:
                assert signal.shape == (action_count,)
        if kwargs.get("return_all_frames"):
            assert len(result[0]["frames"]) == action_count
            assert result[0]["final"] is robo_twin_env_client.last_obs
        else:
            assert result[0] is robo_twin_env_client.last_obs
        for recorded, action in zip(state.action_records(), actions, strict=True):
            assert recorded.action.data.dtype == np.float64
            np.testing.assert_array_equal(recorded.action.data, action)


@pytest.mark.parametrize(
    "policy,backend,action_type,dim,history_length", [("vla", "lingbot", "ee", 16, 0), ("wam", "fast-wam", "qpos", 14, 0), ("wam", "uniwam", "qpos", 14, 16)]
)
def test_policy_capture_exports_only_executed_actions_with_their_inputs(
    facade, make_server_and_client, tmp_path, policy, backend, action_type, dim, history_length
):
    state = EnvState(tmp_path)
    state.start_task(instruction="native instruction", config=Payload("test", {"arguments": {"robot_name": "robotwin"}}))
    task = facade._env.venv.envs[0].task
    task.success_at = 3
    commands = np.arange(4 * dim, dtype=np.float64).reshape(4, dim)
    inputs = []

    def predict(obs):
        inputs.append(deepcopy(obs))
        return commands

    with make_server_and_client(facade, "socket") as rpc_client:
        robo_twin_env_client = RoboTwinEnvClient(rpc_client, expected_meta=facade.get_env_meta())
        environment = CapturingEnvClient(robo_twin_env_client, state, capture_call=partial(capture_robotwin_call, robo_twin_env_client))
        primitives = RoboTwinPrimitives(
            env=environment,
            model=SimpleNamespace(infer=predict, predict=predict, action_type=action_type, history_length=history_length),
            seed=7,
            check_cancelled=lambda: None,
            policy_kind=policy,
            policy_backend=backend,
        )
        toolkit = Toolkit(state=state, dashboard_events=NullDashboardEventSink(), memory=MemoryManager(tmp_path / "memory"))
        toolkit.get_env_state = lambda **kw: ToolResult(data={})
        name = "lingbot_act" if policy == "vla" else "wam_act"
        toolkit.add_tool(getattr(primitives, name))
        toolkit.add_tool(direct_action_tool(environment.action_specs, primitives.execute_action))
        for tool_name, args in (("execute_action", {"values": [0.0] * 14, "action_type": "qpos"}), (name, {"prompt": "policy subtask"})):
            tool_id = state.register_tool_call(planner_id=None, name=tool_name, arguments=Payload("json", args))
            with ToolCallCapture(state, tool_id).bind():
                result = toolkit.execute_tool(tool_name, args)
            assert not result.is_error, result.data
        assert robo_twin_env_client.terminated

    state.end_task(status="completed", stop_reason="finish", result=Payload("robotwin.result", {"environment_success": True}))
    root = state.save_planner_trajectory()
    trajectory = next(iter_trajectories(root))
    direct, first, last = trajectory["actions"]
    (prediction,) = trajectory["predictions"]
    (model_input,) = inputs
    instruction = "policy subtask" if policy == "wam" else "native instruction"
    assert model_input["task_language"] == prediction["instruction"] == instruction
    if history_length:
        expected_history = np.array([[0] * 14, [1] * 14], dtype=np.float64)
        expected_history[:, [6, 13]] = 0.5
        np.testing.assert_array_equal(model_input["qpos_history"], expected_history)
        np.testing.assert_array_equal(robo_twin_env_client.qpos_history[:, 0], [0, 1, 2, 3])
    else:
        assert "qpos_history" not in model_input
    assert [a["source"] for a in (direct, first, last)] == ["direct", "vla", "vla"]
    assert prediction["action_ids"] == [first["action_id"], last["action_id"]]
    for action, command in zip((first, last), commands[:2], strict=True):
        assert action["action"]["format"] == f"robotwin.action.{action_type}"
        np.testing.assert_array_equal(read_array(root, action["action"]["data"]), command)
    before = first["before_observation"]["payload"]["data"]
    for name, camera in model_input["views"].items():
        np.testing.assert_array_equal(read_array(root, before["observation"][CAMERAS[name]]["rgb"]), camera["rgb"])
    assert select_vla_segments(trajectory)["segments"] == [{"start_index": 1, "stop_index": 3, "instruction": instruction}]


def test_failed_chunk_discards_its_steps_but_keeps_prior_calls(facade, make_server_and_client, tmp_path):
    task = facade._env.venv.envs[0].task
    task.fail_at = 3
    state = EnvState(tmp_path)
    state.start_task(instruction="native instruction", config=Payload("json", {}))
    planner = state.register_planner(backend="api")
    tool_id = state.register_tool_call(planner_id=planner, name="move", arguments=Payload("json", {}))
    with make_server_and_client(facade, "socket") as rpc_client:
        robo_twin_env_client = RoboTwinEnvClient(rpc_client, expected_meta=facade.get_env_meta())
        environment = CapturingEnvClient(robo_twin_env_client, state, capture_call=partial(capture_robotwin_call, robo_twin_env_client))
        with ToolCallCapture(state, tool_id).bind():
            environment.step(np.zeros(14))
            with environment.prediction("native instruction"):
                with pytest.raises(RpcError, match="native action failed"):
                    environment.chunk_step(np.zeros((5, 16)), action_type="ee")
    assert len(task.executed) == 3
    assert len(state.action_records()) == 1
    assert state.prediction_records()[0].action_ids == []


@pytest.mark.parametrize("action_type,dim", [("qpos", 14), ("ee", 16)])
def test_wam_executes_selected_control_and_refreshes_observation(action_type, dim):
    status = {"eval_success": False, "step_lim": 20, "take_action_cnt": 0}
    environment = Mock(terminated=False, truncated=False, last_info={"episode_status": status, "robot_state": {"qpos_target14": np.zeros(14)}})
    environment.get_task_language.return_value = "native task"
    environment.render_camera.return_value = np.zeros((8, 8, 3), np.uint8)

    def step(actions, **kwargs):
        assert kwargs["action_type"] == action_type
        status["take_action_cnt"] += len(actions)
        environment.last_info["robot_state"] = {"qpos_target14": np.full(14, status["take_action_cnt"])}
        return ({}, 0, False, False, {**environment.last_info, "executed_actions": len(actions)})

    environment.chunk_step.side_effect = step
    environment.reset.return_value = ({}, {})
    model = Mock(action_type=action_type, history_length=0, predict=Mock(return_value=np.zeros((3, dim))))
    primitive = RoboTwinPrimitives(env=environment, model=model, seed=0, check_cancelled=lambda: None, policy_kind="wam")
    primitive.reset()
    model.reset.assert_called_once()
    assert primitive.wam_act("subtask").data["executed_steps"] == 3
    assert primitive.wam_act().data["executed_steps"] == 3
    calls = model.predict.call_args_list
    assert all("qpos_history" not in call.args[0] for call in calls)
    assert [call.args[0]["task_language"] for call in calls] == ["subtask", "native task"]
    np.testing.assert_array_equal(calls[1].args[0]["robot_state"]["qpos_target14"], np.full(14, 3))
