# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证动作模型的请求与响应协议。

Offline contracts for RoboCasa live-task VLA execution."""

from __future__ import annotations
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np
import pytest
from environments.simulation.robocasa.action_models.vla_server import normalize_legacy_processor_geometry
from environments.simulation.robocasa.planner_prompts.build_planner_prompts import system_prompt
from environments.simulation.robocasa.planner_tools.planner_tool_registration import capture_robocasa_call
from environments.simulation.robocasa.planner_tools.robot_action_primitives import RoboCasaPrimitives
from environments.simulation.robocasa.robot_connection_and_control.robot_command_client import RoboCasaEnvClient
from environments.simulation.robocasa.robot_connection_and_control.robot_command_server import RoboCasaEnvFacade, default_cams
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.flywheel.convert_recorded_trajectories import select_vla_segments
from harnessvla.flywheel.read_trajectory_records import iter_trajectories, read_array
from harnessvla.memory import MemoryManager
from harnessvla.planner_prompts.format_prompt_sections import format_prompt
from harnessvla.robots.components.action_spec import box_action_spec
from harnessvla.robots.components.env_facade_base import BaseEnvFacade
from harnessvla.session import EnvState, Payload
from harnessvla.session.env_capture import CapturingEnvClient, ToolCallCapture
from harnessvla.tools import Toolkit, ToolResult, iter_tools
from harnessvla.tools.direct_action import direct_action_tool
from harnessvla.utils.rpc import RpcError


class RecordingRldx:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, prompt: str, max_chunks: int, n_action_steps: int, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "max_chunks": max_chunks, "n_action_steps": n_action_steps, **kwargs})
        return {"ok": True, "prompt": prompt, "status": "cap"}


def fake_primitives(task_language: str) -> tuple[RoboCasaPrimitives, RecordingRldx]:
    rldx = RecordingRldx()
    primitives = RoboCasaPrimitives.__new__(RoboCasaPrimitives)
    primitives.env = SimpleNamespace(current_raw_obs={"language": task_language}, get_task_language=lambda: task_language)
    primitives._rldx = rldx
    primitives._vla_desync = True
    primitives._recording = False
    primitives.record_frame = lambda: None
    return primitives, rldx


def test_prompt_requires_live_task_language_and_fresh_geometry(tmp_path: Path) -> None:
    rendered = format_prompt(
        system_prompt(),
        variables={"task_name": "OpenDrawer", "reference_tag": "OpenDrawer_s0", "memory_profile": "hf", "memory_dir": str(tmp_path / "results")},
    )

    assert "complete live task_language" in rendered
    assert "Never shorten, paraphrase" in rendered
    assert "Only after two" in rendered
    assert "consecutive calls with no contact and no visible semantic progress" in rendered
    assert "Historical entries may name vla_act" in rendered
    assert "Never replay stored xyz, xy, pixels, base poses" in rendered
    assert "{{" not in rendered


def test_vla_tool_schema_hides_historical_prompt_override() -> None:
    vla_specs = {spec.name: spec for spec in iter_tools(RoboCasaPrimitives) if spec.name.startswith("rldx_")}

    assert set(vla_specs) == {"rldx_skill", "rldx_arm"}
    for spec in vla_specs.values():
        schema = spec.input_schema
        assert schema["required"] == ["prompt"]
        assert "use_prompt" not in schema["properties"]
        assert "complete live task_language" in spec.description


def test_vla_always_uses_live_task_language_and_preserves_continuity() -> None:
    task_language = "Pick the squash up and place it in the microwave."
    primitives, rldx = fake_primitives(task_language)

    first = primitives.rldx_skill(prompt="Pick the squash up.", use_prompt=True, max_chunks=3).data
    second = primitives.rldx_arm(prompt="Place it in the microwave.", use_prompt=True, max_chunks=4).data

    assert [call["prompt"] for call in rldx.calls] == [task_language, task_language]
    assert rldx.calls[0]["force_reset"] is True
    assert rldx.calls[1]["force_reset"] is False
    assert primitives._vla_desync is False
    assert first["effective_prompt"] == task_language
    assert first["effective_max_chunks"] == 3
    assert first["prompt_overridden"] is True
    assert first["requested_prompt"] == "Pick the squash up."
    assert second["effective_prompt"] == task_language
    assert second["effective_max_chunks"] == 4
    assert second["prompt_overridden"] is True


def test_environment_max_chunks_locks_the_formal_protocol(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = fake_primitives(task_language)
    monkeypatch.setenv("RLDX_MAX_CHUNKS", "40")

    result = primitives.rldx_skill(prompt=task_language, max_chunks=70).data

    assert rldx.calls[0]["max_chunks"] == 40
    assert result["effective_max_chunks"] == 40


def test_ordinary_robocasa_keeps_default_max_chunks_at_70(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = fake_primitives(task_language)
    monkeypatch.delenv("RLDX_MAX_CHUNKS", raising=False)

    result = primitives.rldx_skill(prompt=task_language).data

    assert rldx.calls[0]["max_chunks"] == 70
    assert result["effective_max_chunks"] == 70


def test_environment_locks_all_formal_rldx_runtime_values(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = fake_primitives(task_language)
    monkeypatch.setenv("RLDX_MAX_CHUNKS", "40")
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    monkeypatch.setenv("RLDX_SETTLE_PATIENCE", "999")

    result = primitives.rldx_skill(prompt=task_language, max_chunks=2, n_action_steps=1, settle_patience=2).data

    assert rldx.calls[0]["max_chunks"] == 40
    assert rldx.calls[0]["n_action_steps"] == 8
    assert rldx.calls[0]["settle_patience"] == 999
    assert result["effective_max_chunks"] == 40
    assert result["effective_n_action_steps"] == 8
    assert result["effective_settle_patience"] == 999


def test_invalid_vla_budgets_return_errors_without_executing_rldx(monkeypatch) -> None:
    monkeypatch.delenv("RLDX_MAX_CHUNKS", raising=False)
    monkeypatch.delenv("RLDX_ACTION_STEPS_PER_CHUNK", raising=False)
    monkeypatch.delenv("RLDX_SETTLE_PATIENCE", raising=False)

    for arguments, parameter in (({"max_chunks": 0}, "max_chunks"), ({"n_action_steps": 0}, "n_action_steps"), ({"settle_patience": 0}, "settle_patience")):
        primitives, rldx = fake_primitives("Open the left drawer.")

        result = primitives.rldx_skill(prompt="Open the left drawer.", **arguments).data

        assert result == {"error": f"{parameter} must be positive; VLA was not executed"}
        assert rldx.calls == []


def test_matching_vla_prompt_is_reported_without_override() -> None:
    task_language = "Open the left drawer."
    primitives, rldx = fake_primitives(task_language)

    result = primitives.rldx_skill(prompt=task_language, use_prompt=False).data

    assert rldx.calls[0]["prompt"] == task_language
    assert result["effective_prompt"] == task_language
    assert result["prompt_overridden"] is False
    assert "requested_prompt" not in result


def test_vla_does_not_run_without_environment_task_language() -> None:
    primitives, rldx = fake_primitives("")

    result = primitives.rldx_skill(prompt="atomic fallback", use_prompt=True).data

    assert "task language is unavailable" in result["error"]
    assert rldx.calls == []
    assert primitives._vla_desync is True


def test_legacy_rldx_processor_null_geometry_uses_release_defaults(monkeypatch) -> None:
    processor = SimpleNamespace(image_max_area=None, image_resize_m=None, random_crop_fraction=None, random_rotation_angle=None, color_jitter_params=None)
    calls = []

    def fake_build(candidate):
        calls.append((candidate.image_max_area, candidate.image_resize_m))
        return "train-transform", "eval-transform"

    monkeypatch.setattr("environments.simulation.robocasa.action_models.vla_server.build_processor_image_transforms", fake_build)

    assert normalize_legacy_processor_geometry(processor) is True
    assert processor.image_max_area == 65536
    assert processor.image_resize_m == 32
    assert processor.train_image_transform == "train-transform"
    assert processor.eval_image_transform == "eval-transform"
    assert calls == [(65536, 32)]


def test_current_rldx_processor_geometry_is_not_rebuilt(monkeypatch) -> None:
    processor = SimpleNamespace(image_max_area=131072, image_resize_m=64)

    def unexpected_build(candidate):
        raise AssertionError(f"unexpected transform rebuild for {candidate!r}")

    monkeypatch.setattr("environments.simulation.robocasa.action_models.vla_server.build_processor_image_transforms", unexpected_build)

    assert normalize_legacy_processor_geometry(processor) is False
    assert processor.image_max_area == 131072
    assert processor.image_resize_m == 64


class FakePolicyBackend:
    action_dim = 12

    def __init__(self):
        self.executed = []
        self.reset_count = 0
        self.observation_reads = 0
        self.fail_at = None
        self.obs = {
            key: np.zeros(size)
            for key, size in (
                ("robot0_eef_pos", 3),
                ("robot0_eef_quat", 4),
                ("robot0_gripper_qpos", 2),
                ("robot0_base_pos", 3),
                ("robot0_base_quat", 4),
                ("robot0_base_to_eef_pos", 3),
                ("robot0_base_to_eef_quat", 4),
            )
        }

    def reset(self):
        self.reset_count += 1
        self.executed.clear()
        for value in self.obs.values():
            value.fill(0)
        return self.obs

    def _get_observations(self):
        self.observation_reads += 1
        return self.obs

    def step(self, action):
        self.executed.append(action.copy())
        count = len(self.executed)
        for value in self.obs.values():
            value.fill(count)
        if count == self.fail_at:
            raise RuntimeError("native step failed")
        return self.obs, float(count), False, {"count": count}

    def _check_success(self):
        return False

    def get_ep_meta(self):
        return {"lang": "Open the left drawer."}

    def render_camera(self, camera_name, height, width, depth=False):
        assert not depth
        rows = np.arange(height, dtype=np.uint8) + 10 * len(self.executed)
        return np.broadcast_to(rows[:, None, None], (height, width, 3)).copy()


class FakeActionModel:
    def __init__(self):
        self.inputs = []

    def get_modality_config(self):
        return {"video_delta_indices": [-2, 0], "hist_maxlen": 3}

    def predict(self, obs, options):
        self.inputs.append((deepcopy(obs), deepcopy(options)))
        return {
            "action.end_effector_position": np.full((1, 4, 3), 0.25),
            "action.end_effector_rotation": np.full((1, 4, 3), 0.1),
            "action.gripper_close": np.array([[[0.2], [0.8], [0.4], [0.6]]]),
            "action.base_motion": np.tile([0.8, -0.8, 0.2, -0.2], (1, 4, 1)),
            "action.control_mode": np.full((1, 4, 1), 0.2),
        }


@pytest.fixture
def facade(monkeypatch):
    for name in ("RLDX_RESET_SEED", "RLDX_VIDEO_DIR", "RLDX_MAX_CHUNKS", "RLDX_ACTION_STEPS_PER_CHUNK", "RLDX_SETTLE_PATIENCE"):
        monkeypatch.delenv(name, raising=False)
    facade = RoboCasaEnvFacade.__new__(RoboCasaEnvFacade)
    facade.env = FakePolicyBackend()
    facade.cameras = default_cams
    facade.camera_h = facade.camera_w = 4
    facade._meta = {"camera_h": 4, "camera_w": 4}
    facade.render_camera = facade.env.render_camera
    facade.grasp_contact = lambda: (False, None)
    facade.reassemble_env_action = lambda action: action
    facade.get_action_spec = lambda: {"default": box_action_spec(-np.ones(12), np.ones(12), "test action")}
    BaseEnvFacade.__init__(facade)
    return facade


def _primitives(env, tmp_path):
    primitives = RoboCasaPrimitives(env, tmp_path, 4, FakeActionModel(), allow_reset=False)
    skill = primitives._rldx
    skill.VLA_OBS_RES = 4
    # Stand in for the optional RoboCasa converter; keep the skill's conversion call.
    skill._unmap = lambda fields: np.concatenate([
        np.where(value >= 0.5, 1.0, -1.0) if key in ("action.gripper_close", "action.control_mode") else value for key, value in fields.items()
    ])
    return primitives


@pytest.mark.parametrize(("transport", "mode"), [("socket", "capture"), ("http", "unwrapped")])
def test_robocasa_tools_capture_executed_actions_and_rldx_history(facade, transport, make_server_and_client, tmp_path, monkeypatch, mode):
    state = EnvState(tmp_path)
    recording = mode == "capture"
    planner = None
    if recording:
        state.start_task(instruction="Open the left drawer.", config=Payload("test", {}))
        planner = state.register_planner(backend="api")
    monkeypatch.setattr("harnessvla.utils.substitute_template_variables.get_output_dir", lambda: tmp_path)
    toolkit = Toolkit(state=state, dashboard_events=NullDashboardEventSink(), memory=MemoryManager(tmp_path / "memory"))
    monkeypatch.setattr(toolkit, "get_env_state", lambda **kw: ToolResult(data=kw["result"]))

    def invoke(name, arguments):
        capture = None
        if recording:
            tool_id = state.register_tool_call(planner_id=planner, name=name, arguments=Payload("json", arguments))
            capture = ToolCallCapture(state, tool_id)
        with capture.bind() if capture else nullcontext():
            result = toolkit.execute_tool(name, arguments).data
        assert "error" not in result
        return result

    with make_server_and_client(facade, transport) as rpc_client:
        robo_casa_env_client = RoboCasaEnvClient(rpc_client, expected_meta=facade._meta)
        environment = (
            robo_casa_env_client
            if mode == "unwrapped"
            else CapturingEnvClient(robo_casa_env_client, state, capture_call=partial(capture_robocasa_call, robo_casa_env_client))
        )
        primitives = _primitives(environment, tmp_path)
        assert primitives._rldx.env is environment
        toolkit.add_tools(iter_tools(primitives))
        toolkit.add_tool(direct_action_tool(environment.action_specs, primitives.execute_action))
        invoke("set_gripper", {"steps": 1})
        result = invoke("rldx_arm", {"prompt": "Open it", "max_chunks": 2, "n_action_steps": 2, "base_clip": 0.1, "settle_patience": 99})
        assert result["steps_applied"] == 4
        assert result["effective_prompt"] == "Open the left drawer."
        invoke("release", {"steps": 1})
        invoke("execute_action", {"values": [0.2] * 12})
        np.testing.assert_array_equal(robo_casa_env_client.last_obs["robot0_eef_pos"], [7] * 3)
        assert "images" not in robo_casa_env_client.last_obs
    assert facade.env.reset_count == 2
    assert len(facade.env.executed) == 7
    assert facade.env.observation_reads == 0
    np.testing.assert_allclose(facade.env.executed[1][7:11], [0.1, -0.1, 0.1, -0.1])
    assert [a[6] for a in facade.env.executed[1:5]] == [-1, 1, -1, 1]
    inputs = primitives._rldx._vla_client.inputs
    assert len(inputs) == 2
    for index, (observation, options) in enumerate(inputs):
        assert options == {"reset_memory": [index == 0]}
        assert observation["annotation.human.task_description"] == ["Open the left drawer."]
        for camera in default_cams:
            history = observation[f"video.{camera}"]
            assert history.shape == (1, 2, 4, 4, 3)
            for frame, count in enumerate((1, 1 + index * 2)):
                np.testing.assert_array_equal(history[0, frame, :, 0, 0], np.arange(4)[::-1] + count * 10)
        for key, value in observation.items():
            if key.startswith("state."):
                np.testing.assert_array_equal(value, np.full_like(value, 1 + index * 2))
    if not recording:
        assert state.action_records() == state.prediction_records() == []
        assert not (tmp_path / "trajectories").exists()
        return

    state.end_task(status="completed", stop_reason="finish")
    root = state.save_planner_trajectory()
    trajectory = next(iter_trajectories(root))
    actions = trajectory["actions"]
    assert [a["source"] for a in actions] == ["tool_computed"] + ["vla"] * 4 + ["tool_computed", "direct"]
    for index, (action, executed) in enumerate(zip(actions, facade.env.executed, strict=True)):
        native = read_array(root, action["action"]["data"])
        assert native.dtype == np.float64
        np.testing.assert_array_equal(native, executed)
        before = action["before_observation"]["payload"]["data"]
        np.testing.assert_array_equal(read_array(root, before["robot0_eef_pos"]), [index] * 3)
        for camera in default_cams:
            image = read_array(root, before["images"][camera])
            np.testing.assert_array_equal(image[:, 0, 0], np.arange(4)[::-1] + index * 10)
    first, second = trajectory["predictions"]
    assert first["instruction"] == second["instruction"] == "Open the left drawer."
    assert first["action_ids"] == [a["action_id"] for a in actions[1:3]]
    assert second["action_ids"] == [a["action_id"] for a in actions[3:5]]


def test_robocasa_failed_step_keeps_prior_steps_and_ends_prediction_scope(facade, make_server_and_client, tmp_path):
    state = EnvState(tmp_path)
    state.start_task(instruction="Open drawer", config=Payload("test", {"arguments": {"robot_name": "robocasa"}}))
    tool_id = state.register_tool_call(planner_id=state.register_planner(backend="api"), name="rldx_skill", arguments=Payload("json", {}))
    capture = ToolCallCapture(state, tool_id)
    with make_server_and_client(facade, "http") as rpc_client:
        robo_casa_env_client = RoboCasaEnvClient(rpc_client, expected_meta=facade._meta)
        environment = CapturingEnvClient(robo_casa_env_client, state, capture_call=partial(capture_robocasa_call, robo_casa_env_client))
        primitives = _primitives(environment, tmp_path)
        facade.env.fail_at = 2
        with capture.bind():
            with pytest.raises(RpcError, match="native step failed"):
                primitives._rldx.run("Open drawer", max_chunks=1, n_action_steps=3)
            assert capture.prediction_id is None
            assert len(state.action_records()) == 1
            assert state.prediction_records()[0].action_ids == ["A1"]
            np.testing.assert_array_equal(robo_casa_env_client.last_obs["robot0_base_to_eef_pos"], np.full(3, 1))
            np.testing.assert_array_equal(facade.env.obs["robot0_base_to_eef_pos"], np.full(3, 2))
            primitives._rldx.run("Open drawer", max_chunks=1, n_action_steps=2)
            environment.step(np.zeros(12))
    first, recovered, following, last = state.action_records()
    assert first.source == "vla" and last.source == "tool_computed"
    assert recovered.before_observation_id != first.after_observation_id
    before = state.get_observation(recovered.before_observation_id).payload
    assert before.data is None
    assert before.completeness == "partial"
    assert before.missing[""].reason == "capture_failed"
    assert following.before_observation_id == recovered.after_observation_id
    np.testing.assert_array_equal(state.get_observation(following.before_observation_id).payload.data["robot0_base_to_eef_pos"], np.full(3, 3))
    state.end_task(status="completed", stop_reason="finish", result=Payload("test", {"environment_success": True}))
    trajectory = next(iter_trajectories(state.save_planner_trajectory()))
    vla_segments = select_vla_segments(trajectory)
    assert [(item["start_index"], item["stop_index"]) for item in vla_segments["segments"]] == [(0, 1), (2, 3)]
    assert [item["action_id"] for item in vla_segments["rejected"]] == [recovered.action_id]
