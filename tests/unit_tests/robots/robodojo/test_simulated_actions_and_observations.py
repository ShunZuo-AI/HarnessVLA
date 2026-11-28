# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证RLinf 到 HarnessVLA 的环境动作、观测与诊断适配。

Agent-only observation, policy shape and CLI configuration contracts."""

from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from environments.simulation.robodojo.action_models.awomo05_client import Awomo05Client
from environments.simulation.robodojo.action_models.vpp2_client import VPP2Client
from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit, capture_robodojo_call
from environments.simulation.robodojo.register_robot_environment import flywheel_config
from environments.simulation.robodojo.robot_connection_and_control import robot_command_server as env_server
from environments.simulation.robodojo.robot_connection_and_control.env_facade import RoboDojoEnvFacade
from environments.simulation.robodojo.robot_connection_and_control.robot_command_client import RoboDojoEnvClient
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.flywheel.convert_recorded_trajectories import read_frame, resolve_action_config
from harnessvla.flywheel.read_trajectory_records import iter_trajectories
from harnessvla.memory import MemoryManager
from harnessvla.session import Payload
from harnessvla.session.env_capture import ToolCallCapture


def test_server_arguments_reach_runtime_config():
    command_line_options = env_server.build_parser().parse_args([
        "--task",
        "fill_pen_holder",
        "--layout",
        "8",
        "--random",
        "--env-cfg-type",
        "arx_x5",
        "--source-root",
        "/data/code",
        "--save-dir",
        "/data/output",
        "--cuda-device",
        "2",
        "--headless",
        "--max-episode-steps",
        "1200",
    ])
    config = env_server.build_config(command_line_options)
    assert config.seed == 8 and not config.auto_reset
    assert config.task_config.task_name == "fill_pen_holder"
    assert config.task_config.source_root == "/data/code"
    assert config.task_config.save_dir == "/data/output"
    assert config.task_config.cuda_device == 2
    assert config.task_config.headless and config.task_config.random
    assert config.task_config.max_episode_steps == 1200
    assert env_server.build_config(env_server.build_parser().parse_args([])).task_config.source_root is None
    with pytest.raises(ValueError, match="one environment"):
        env_server.build_config(env_server.build_parser().parse_args(["--num-envs", "2"]))


def test_policy_vectors_map_to_native_keys(agent_module):
    action = agent_module._policy_action(np.arange(14))
    assert list(action) == ["left_arm_joint_state", "right_arm_joint_state", "left_ee_joint_state", "right_ee_joint_state"]
    assert [v.tolist() for v in action.values()] == [list(range(6)), list(range(6, 12)), [12], [13]]
    assert agent_module._policy_action(action) is action


@pytest.mark.parametrize("action", [np.zeros((1, 14)), np.zeros(13), np.zeros((50, 14)), np.full(14, np.nan)])
def test_policy_shape_fails_before_motion(agent_module, make_agent, action):
    agent = make_agent(SimpleNamespace())
    with pytest.raises(ValueError, match="shape"):
        agent.step_native(action)


def test_camera_and_language_preserve_rpc_contract(make_agent):
    frames = []
    camera = {"color": np.zeros((2, 3, 3), dtype=np.uint8), "depth": np.ones((2, 3)), "intrinsic_matrix": np.eye(3), "extrinsic_matrix": np.eye(4)}
    environment = SimpleNamespace(
        get_obs=lambda env_idx: {"vision": {"cam_head": camera}, "state": {}},
        obs_manager=SimpleNamespace(desc_manager=SimpleNamespace(get_one_description=lambda: ["Pick the object."])),
    )
    agent = make_agent(environment, recorder=SimpleNamespace(record=frames.append))
    facade = env_server.RoboDojoEnvFacade(agent)
    meta = facade.get_camera_meta("cam_head")
    assert (meta["height"], meta["width"]) == (2, 3)
    np.testing.assert_array_equal(meta["intrinsic_matrix"], np.eye(3))
    np.testing.assert_array_equal(meta["extrinsic_matrix"], np.eye(4))
    rgb, depth = facade.render_camera("cam_head", depth=True)
    assert rgb.shape == (2, 3, 3) and depth.shape == (2, 3)
    assert facade.get_obs()["instruction"] == facade.get_task_language() == "Pick the object."
    assert len(frames) == 1
    with pytest.raises(IndexError):
        agent._sub_env(1)
    with pytest.raises(ValueError, match="unknown camera"):
        facade.get_camera_meta("missing")


class FakeRoboDojoScene:
    def __init__(self):
        self.take_action_cnt = [0]
        self.step_lim = 99
        self.end_flag = [False]
        self.robot_manager = SimpleNamespace(robot_list=[SimpleNamespace(type="target", arm_name=f"{arm}_arm") for arm in ("left", "right")])
        self.executed = []
        self.frames = []
        self.reset_count = 0
        self.obs = {"state": {}, "vision": {}, "score": 100}
        for arm in ("left", "right"):
            self.obs["state"].update({
                f"{arm}_ee_pose": np.array([0, 0, 1.0, 1, 0, 0, 0]),
                f"{arm}_ee_joint_state": np.array([0.2]),
                f"{arm}_arm_joint_state": np.zeros(6),
            })
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            self.obs["vision"][camera] = {
                "color": np.zeros((2, 2, 3), dtype=np.uint8),
                "depth": np.ones((2, 2)),
                "intrinsic_matrix": np.eye(3),
                "extrinsic_matrix": np.eye(4),
            }
        self.obs_manager = SimpleNamespace(desc_manager=SimpleNamespace(get_one_description=lambda: ["pick bottle"]))

    def reset(self, **kwargs):
        self.reset_count += 1

    def get_obs(self, env_idx=0):
        return self.obs

    def is_success(self, env_idx=0):
        return False

    def get_motion_state(self):
        state = self.obs["state"]
        return {
            "targets": {name: value.tolist() for name, value in state.items() if name.endswith("_joint_state")},
            **{f"{arm}_gripper": float(state[f"{arm}_ee_joint_state"][0]) for arm in ("left", "right")},
        }

    def apply_action(self, action, action_type, *, eval_fair):
        self.executed.append((deepcopy(action), action_type))
        self.take_action_cnt[0] += 1
        count = self.take_action_cnt[0]
        z = [1, 1, 0.9, 0.96, 0.96][count - 1]
        for arm in ("left", "right"):
            self.obs["state"][f"{arm}_ee_pose"][2] = z
        for camera in self.obs["vision"].values():
            camera["color"].fill(count)


@pytest.fixture
def scene(make_agent, agent_module, monkeypatch):
    scene = FakeRoboDojoScene()
    scene.agent = make_agent(
        scene,
        meta={"mode": "dev", "layout": 0},
        slot=SimpleNamespace(env=scene, apply_action=scene.apply_action),
        recorder=SimpleNamespace(record=lambda obs: scene.frames.append(deepcopy(obs))),
    )
    scene.agent.venv.reset = scene.reset
    scene.agent.get_motion_state = scene.get_motion_state
    monkeypatch.setattr(agent_module.SafetyMonitor, "check", lambda self, env: [])
    monkeypatch.setattr(agent_module, "_reward_details", lambda *a: {"reward": 0.5})
    monkeypatch.setattr(agent_module, "_status", lambda env, monitor: {"step": env.take_action_cnt[0], "step_limit": env.step_lim})
    return scene


@pytest.mark.parametrize("capture", [False, True])
def test_camera_sync_is_limited_to_captured_steps(scene, monkeypatch, capture):
    previous_vision = deepcopy(scene.obs["vision"])
    for camera in previous_vision.values():
        camera["color"].fill(255)
    reads = 0

    def get_obs(env_idx=0):
        nonlocal previous_vision, reads
        reads += 1
        obs = deepcopy(scene.obs)
        obs["vision"], previous_vision = previous_vision, obs["vision"]
        return obs

    monkeypatch.setattr(scene, "get_obs", get_obs)
    response = scene.agent.step_native(np.zeros(14), capture=capture)
    assert len(scene.executed) == len(scene.frames) == 1
    if capture:
        before = response["before_observation"]
        after = response["result"][0]
        for obs, value in ((before, 0), (after, 1), (scene.frames[0], 1)):
            for camera in obs["vision"].values():
                np.testing.assert_array_equal(camera["color"], np.full((2, 2, 3), value))
    else:
        assert reads == 1

    reads = 0
    scene.agent.get_obs()
    assert reads == 1


@pytest.mark.parametrize(("eval_fair", "action_kind"), [(False, "joint"), (True, "ee")])
def test_capture_call_preserves_native_action_and_observations(scene, eval_fair, action_kind, make_server_and_client):
    scene.agent.eval_fair = eval_fair
    scene.agent.meta["mode"] = "eval-fair" if eval_fair else "dev"
    facade = RoboDojoEnvFacade(scene.agent)

    if action_kind == "joint":
        command = {"left_arm_joint_state": np.arange(6, dtype=np.float32), "right_ee_joint_state": np.array([0.4], dtype=np.float64)}
    else:
        command = {"left_ee_pose": np.array([0, 0, 0.9, 1, 0, 0, 0])}
    action_type = "ee" if action_kind == "ee" else "joint"
    with make_server_and_client(facade, "socket") as rpc_client:
        robo_dojo_env_client = RoboDojoEnvClient(rpc_client, expected_meta=scene.agent.get_env_meta())
        if eval_fair:
            assert scene.reset_count == 0
            assert robo_dojo_env_client.last_obs["instruction"] == "pick bottle"
        frame_count = len(scene.frames)
        response = capture_robodojo_call(robo_dojo_env_client, "step", command)
    observation, reward, done, info = response["result"]
    assert reward == (0.0 if eval_fair else 0.5)
    assert done is False
    assert info["status"] == {"step": 1, "step_limit": 99}
    np.testing.assert_equal(robo_dojo_env_client.last_obs, observation)
    assert len(scene.frames) == frame_count + 1
    ((native_action, native_type),) = scene.executed
    (step,) = response["steps"]
    assert native_type == action_type
    assert step["action"]["format"] == f"robodojo.action.{action_type}"
    np.testing.assert_equal(step["action"]["data"], native_action)
    for key, value in native_action.items():
        assert step["action"]["data"][key].dtype == value.dtype
    assert step["result"]["format"] == "robodojo.step_result"
    assert step["result"]["data"] == {"reward": reward, "done": done, "info": info}
    np.testing.assert_equal(step["after_observation"]["data"], observation)
    for payload, value in ((response["before_observation"], 0), (step["after_observation"], 1)):
        assert payload["format"] == "robodojo.observation"
        assert ("score" in payload["data"]) is not eval_fair
        for camera in payload["data"]["vision"].values():
            assert camera["color"].dtype == np.uint8
            np.testing.assert_array_equal(camera["color"], np.full((2, 2, 3), value))


@pytest.fixture
def scene_rpc(scene):
    facade = RoboDojoEnvFacade(scene.agent)

    def call(method, *, args=(), kwargs=None, **options):
        return deepcopy(facade._rpc[method](*args, **(kwargs or {})))

    return SimpleNamespace(call=call)


@pytest.mark.parametrize(("backend", "fault"), [("vpp2", None), ("awomo05", None), ("awomo05", "delivery"), ("vpp2", "missing_obs")])
def test_policy_capture_keeps_confirmed_actions(scene, scene_rpc, tmp_path, monkeypatch, backend, fault):
    scene.step_lim = 3
    is_vpp2 = backend == "vpp2"
    instruction = "lift the bottle" if is_vpp2 else "pick bottle"
    observed_steps = []
    if fault == "missing_obs":
        step_native = scene.agent.step_native

        def drop_second_observation(*args, **kwargs):
            response = step_native(*args, **kwargs)
            if scene.take_action_cnt[0] == 2:
                response["result"] = (None, *response["result"][1:])
            return response

        monkeypatch.setattr(scene.agent, "step_native", drop_second_observation)

    def model_call(method, *, args=(), **options):
        if method == "vla.predict":
            assert args[0]["instruction"] == instruction
            return np.zeros((32, 16), dtype=np.float32)
        if method == "vla.get_action":
            return [scene.get_motion_state()["targets"]] * 8
        if method == "vla.update_obs":
            observation, step = args
            assert observation["instruction"] == instruction
            observed_steps.append(step)
            if fault == "delivery" and step == 2:
                raise RuntimeError("model feedback failed")

    robo_dojo_env_client = RoboDojoEnvClient(scene_rpc, expected_meta=scene.agent.get_env_meta(), record_vpp2_history=is_vpp2)
    policy = (VPP2Client if is_vpp2 else Awomo05Client)(SimpleNamespace(call=model_call))
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": robo_dojo_env_client, "vla_client": policy, "vla_backend": backend},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path,
    )
    name = f"{backend}_act"
    arguments = {"instruction": instruction} if is_vpp2 else {}
    state = toolkit.state
    state.start_task(instruction="pick bottle", config=Payload("json", {}))
    tool_id = state.register_tool_call(planner_id=state.register_planner(backend="api"), name=name, arguments=Payload("json", arguments))
    with ToolCallCapture(state, tool_id).bind():
        feedback = toolkit.execute_tool(name, arguments)
    toolkit.close()

    assert feedback.is_error is bool(fault)
    call = state.get_tool_call(tool_id)
    result = call.raw_result.data["data"]
    actions = state.action_records()
    (prediction,) = state.prediction_records()
    assert prediction.instruction == instruction
    assert prediction.action_ids == [action.action_id for action in actions]
    assert result["executed_actions"] == len(scene.executed) == len(actions) == (2 if fault else 3)
    for action, (native, kind) in zip(actions, scene.executed, strict=True):
        assert action.source == "vla" and action.tool_call_id == tool_id
        assert action.action.format == f"robodojo.action.{kind}"
        np.testing.assert_equal(action.action.data, native)
    assert call.after_observation_id == actions[-1].after_observation_id
    assert observed_steps == ([] if is_vpp2 else [0, 1, 2])
    if fault:
        assert result["stop_reason"] == "synchronization_lost"
        assert result["execution_uncertain"] is False
        if fault == "missing_obs":
            payload = state.get_observation(call.after_observation_id).payload
            assert payload.data is None and payload.missing[""].reason == "capture_failed"
            assert "no observation" in result["error"]
        else:
            assert "model feedback failed" in result["error"]
    else:
        assert result["stop_reason"] == "budget_exhausted"
        if backend == "awomo05":
            state.end_task(status="completed", stop_reason="finish")
            root = state.save_planner_trajectory()
            first = next(iter_trajectories(root))["actions"][0]
            action_config = resolve_action_config(flywheel_config, first["action"]["format"])
            frame = read_frame(root, first, instruction, action_config)
            np.testing.assert_allclose(frame["action"], [*np.zeros(12), 0.2, 0.2])
            np.testing.assert_array_equal(frame["observation.images.cam_high"], np.zeros((2, 2, 3)))


def test_gripper_capture_stops_at_the_last_confirmed_action(scene, scene_rpc, tmp_path, monkeypatch):
    slot = scene.agent._sub_env()
    apply_action = slot.apply_action

    def fail_on_second_action(action, action_type, *, eval_fair):
        apply_action(action, action_type, eval_fair=eval_fair)
        if len(scene.executed) == 2:
            raise RuntimeError("native step failed")

    monkeypatch.setattr(slot, "apply_action", fail_on_second_action)
    robo_dojo_env_client = RoboDojoEnvClient(scene_rpc, expected_meta=scene.agent.get_env_meta())
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": robo_dojo_env_client},
        state_output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    state = toolkit.state
    state.start_task(instruction="Open.", config=Payload("json", {}))
    args = {"arm": "left", "val": 1.0, "steps": 3}
    call = state.register_tool_call(planner_id=None, name="set_gripper", arguments=Payload("json", args))
    try:
        with ToolCallCapture(state, call).bind():
            tool_result = toolkit.execute_tool("set_gripper", args)
    finally:
        toolkit.close()
    assert tool_result.is_error and len(scene.executed) == 2
    (confirmed,) = state.action_records()
    assert confirmed.tool_call_id == call and confirmed.source == "tool_computed"
    assert state.get_tool_call(call).missing["after_observation_id"].reason == "capture_failed"


@pytest.mark.parametrize(("method", "stopped"), [("step", "budget"), ("step_joint_update", "native_noop")])
def test_unexecuted_actions_are_not_recorded(scene, scene_rpc, tmp_path, monkeypatch, method, stopped):
    scene.agent.eval_fair = True
    scene.agent.meta["mode"] = "eval-fair"
    if stopped == "native_noop":
        monkeypatch.setattr(scene.agent._sub_env(), "apply_action", lambda *a, **kw: None)

    robo_dojo_env_client = RoboDojoEnvClient(scene_rpc, expected_meta=scene.agent.get_env_meta())
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": robo_dojo_env_client},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path / "state",
        eval_fair=True,
    )
    if stopped == "budget":
        scene.step_lim = scene.take_action_cnt[0]
    state = toolkit.state
    state.start_task(instruction="pick bottle", config=Payload("json", {}))
    tool_id = state.register_tool_call(
        planner_id=state.register_planner(backend="api"), name="set_gripper", arguments=Payload("json", {"arm": "left", "val": 1.0})
    )
    with ToolCallCapture(state, tool_id).bind():
        if method == "step":
            result = toolkit._primitives.env.step(np.zeros(14))
            assert result[3]["executed_actions"] == 0
        else:
            result = toolkit._primitives.env.step_joint_update("left", gripper=1.0)
            assert result["executed_actions"] == 0

    toolkit.close()
    assert scene.executed == []
    assert state.action_records() == []
    call = state.get_tool_call(tool_id)
    assert call.before_observation_id is None
    assert call.after_observation_id is None


def action():
    return [0.1] * 12 + [0.25, 0.75]


@pytest.mark.parametrize("eval_fair", [False, True])
@pytest.mark.parametrize("expected_step", [None, 0])
def test_server_terminal_guard_never_updates_controller_targets(boundary, monkeypatch, eval_fair, expected_step):
    b = boundary
    b.agent.eval_fair = eval_fair
    if eval_fair:
        monkeypatch.setattr(b.agent, "get_status", type(b.agent).get_status.__get__(b.agent))
        b.native.is_success = lambda **kw: pytest.fail("success queried in eval-fair")
    monkeypatch.setattr(b.agent, "get_motion_state", lambda: pytest.fail("terminal targets read"))
    b.native.end_flag[0] = True
    for operation in (
        lambda: b.facade.step(action(), expected_step=expected_step),
        lambda: b.facade.step_joint_update("right", gripper=0.5, expected_step=expected_step),
    ):
        receipt = operation()
        info = receipt[3] if isinstance(receipt, tuple) else receipt
        assert info["executed_actions"] == 0 and info["truncated"]
        assert not info["terminated"]
        if isinstance(receipt, tuple):
            assert "status" in info and "episode_status" not in info
        else:
            assert "episode_status" in info and "status" not in info
        if eval_fair:
            assert "success" not in info.get("status", info.get("episode_status"))
    assert not b.applied
