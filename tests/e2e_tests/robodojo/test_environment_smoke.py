# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证真实仿真启动、观测、动作和重置。

Opt-in real RoboDojo primitive checks; no VLA or SAM3 is needed."""

import os
from pathlib import Path
import numpy as np
import pytest
from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit
from environments.simulation.robodojo.register_robot_environment import get_robot_spec
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.memory import MemoryManager
from tests.e2e_tests.environment_test_helpers import parse_runtime_args, require_rgb, runtime_phase

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(os.environ.get("HARNESSVLA_RUN_ROBODOJO_INTEGRATION") != "1", reason="requires an explicitly reserved GPU and RoboDojo assets"),
]


def check_pose_transition(before, after, *, z_delta=0.0, yaw_deg=0.0):
    """检查实际位移，禁止空操作通过运动验证。"""
    before, after = np.asarray(before), np.asarray(after)
    np.testing.assert_allclose(after[:3], before[:3] + [0, 0, z_delta], atol=0.005)
    half = np.deg2rad(yaw_deg) / 2
    c, s = np.cos(half), np.sin(half)
    w, x, y, z = before[3:]
    expected = np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])
    expected /= np.linalg.norm(expected)
    actual = after[3:] / np.linalg.norm(after[3:])
    angle_error = 2 * np.arccos(np.clip(abs(np.dot(expected, actual)), 0, 1))
    assert angle_error < np.deg2rad(0.5), angle_error


def test_environment_primitives(monkeypatch):
    from harnessvla.utils import run_logging as logging

    output = Path(os.environ["HARNESSVLA_E2E_OUTPUT_DIR"])
    monkeypatch.setattr(logging, "_output_dir", output)
    robot_spec = get_robot_spec()
    runtime_args = parse_runtime_args(robot_spec, ["--task", "put_bottles_into_dustbin", "--seed", "0", "--layout", "0"])
    with runtime_phase(robot_spec, runtime_args, output / "runtime", {"env"}) as kwargs:
        environment = kwargs["env"]
        toolkit = RoboDojoToolkit(
            primitives_kwargs=kwargs, dashboard_events=NullDashboardEventSink(), memory=MemoryManager(output / "memory"), state_output_dir=output / "states"
        )
        try:
            initial = environment.get_motion_state()
            assert environment.policy_observation()["inference_index"] == 0
            record = toolkit._state.latest_record()
            for view in ("head", "left_wrist", "right_wrist"):
                rgb = require_rgb(toolkit._state.load(f"cam_{view}.png"), view)
                world = toolkit._state.load(f"{view}_world_xyz.npy")
                assert world.shape == (*rgb.shape[:2], 3)
                valid = np.argwhere(np.isfinite(world).all(axis=-1))
                assert len(valid)
                pixel = valid[len(valid) // 2].tolist()
                result = toolkit.execute_tool("sample_world_xyz", {"view": view, "pixels": [pixel], "neighborhood": 0}).data
                np.testing.assert_allclose(result["samples"][0]["xyz"], world[tuple(pixel)])
            for arm in ("left", "right"):
                measurements = []
                for value in (0.0, 0.5, 1.0):
                    before = environment.get_motion_state()["targets"]
                    result = toolkit.execute_tool("set_gripper", {"arm": arm, "val": value})
                    assert not result.is_error, result.data
                    execution = result.data["log"]["result"]
                    assert execution["completed"] and execution["executed_steps"] == 10
                    measurements.append(environment.get_motion_state()[f"{arm}_gripper"])
                    after = environment.get_motion_state()["targets"]
                    for key in before:
                        if key != f"{arm}_ee_joint_state":
                            np.testing.assert_allclose(after[key], before[key], atol=1e-6)
                assert measurements[0] < measurements[1] < measurements[2], measurements
                assert measurements[2] - measurements[0] > 0.5, measurements
                pose = environment.get_motion_state()[f"{arm}_eef_pose"]
                target = np.asarray(pose[:3]) + [0, 0, 0.015]
                result = toolkit.execute_tool("move_to", {"arm": arm, "xyz": target.tolist(), "substeps": 25})
                assert not result.is_error, result.data
                execution = result.data["log"]["result"]
                assert execution["completed"] and execution["executed_steps"] > 0, execution
                moved = environment.get_motion_state()[f"{arm}_eef_pose"]
                check_pose_transition(pose, moved, z_delta=0.015)
                assert execution["final_dist_m"] < 0.005, execution
                result = toolkit.execute_tool("rotate_wrist", {"arm": arm, "delta_yaw_deg": 3})
                assert not result.is_error, result.data
                assert result.data["log"]["result"]["completed"], result.data
                check_pose_transition(moved, environment.get_motion_state()[f"{arm}_eef_pose"], yaw_deg=3)
            # Exercise VPP2's native EE route with a measured EE pose, without
            # loading a policy. Analytic execution must already be in its history.
            policy_obs = environment.policy_observation()
            assert policy_obs["inference_index"] == 1
            assert environment._history_step == environment.get_status()["step"]
            state = policy_obs["state"]
            observation, _, _, info = environment.step({
                "left_ee_pose": state[:7],
                "left_ee_joint_state": state[7:8],
                "right_ee_pose": state[8:15],
                "right_ee_joint_state": state[15:16],
            })
            assert info["executed_actions"] == 1
            latest = environment.policy_observation()
            for rgb, camera in zip(latest["history"][-1], ("cam_head", "cam_left_wrist", "cam_right_wrist")):
                np.testing.assert_array_equal(rgb, observation["vision"][camera]["color"])
            assert environment._history_step == environment.get_status()["step"]
            environment.reset()
            reset_input = environment.policy_observation()
            assert reset_input["inference_index"] == 0 and environment._history_step == 0
            assert toolkit._state.get(record.step_idx).step_idx == record.step_idx
            final = environment.get_motion_state()
            for arm in ("left", "right"):
                np.testing.assert_allclose(final[f"{arm}_eef_pose"][:3], initial[f"{arm}_eef_pose"][:3], atol=0.02)
            finish = toolkit.execute_tool("finish", {"status": "stuck", "summary": "bounded primitive checks"})
            assert finish.data["_finish"]
            toolkit.cancel_active_and_wait()
            before_score = environment.get_status()["step"]
            success = toolkit.solved()
            metrics = toolkit.evaluation_metrics(success=success)
            native = environment.get_reward_details()
            assert metrics["score"] == (100.0 if success else native["score"])
            assert environment.get_status()["step"] == before_score
            assert environment.get_score() == native["score"]
        finally:
            toolkit.close()
