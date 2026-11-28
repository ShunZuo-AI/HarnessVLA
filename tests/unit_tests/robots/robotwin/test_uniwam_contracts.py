# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证UniWAM 动作模型接口。

Feedback history and request isolation without simulator/model dependencies."""

from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import pytest
from environments.simulation.robotwin.planner_tools.robot_action_primitives import RoboTwinPrimitives
from environments.simulation.robotwin.robot_connection_and_control.robot_command_client import RoboTwinEnvClient


class FeedbackRPC:
    """返回不同于请求值的原生状态反馈。"""

    def __init__(self):
        self.count = 0
        self.limit = 100
        self.with_history = True
        self.last_result = None

    def info(self, states=()):
        result = {
            "instruction": "Use the hammer to beat the block.",
            "robot_state": {"qpos_target14": np.full(14, self.count)},
            "episode_status": {"actual_seed": 7, "eval_success": False, "take_action_cnt": self.count, "step_lim": self.limit},
            "executed_actions": len(states),
            "per_step": [{"qpos_target14": state} if self.with_history else {} for state in states],
        }
        return result

    def call(self, method, args=(), kwargs=None, **unused):
        if method == "env.get_env_meta":
            return {"seed": 7}
        if method == "env.reset":
            self.count = 0
            return {}, self.info()
        if method == "env.get_task_language":
            return self.info()["instruction"]
        if method == "env.render_camera":
            return np.zeros((240, 320, 3), dtype=np.uint8)
        assert method in {"env.step", "env.chunk_step"}
        count = 1 if method == "env.step" else len(args[0])
        states = []
        for _ in range(min(count, self.limit - self.count)):
            self.count += 1
            states.append(np.full(14, self.count))
        self.last_result = {}, 0.0, False, self.count >= self.limit, self.info(states)
        return self.last_result


def test_history_covers_step_chunk_truncation_and_reset():
    rpc_client = FeedbackRPC()
    environment = RoboTwinEnvClient(rpc_client, expected_meta={"seed": 7})
    np.testing.assert_array_equal(environment.qpos_history, np.zeros((1, 14)))
    environment.step(np.full(14, -99))
    environment.chunk_step(np.full((20, 14), -99))
    np.testing.assert_array_equal(environment.qpos_history[:, 0], np.arange(6, 22))
    rpc_client.last_result[4]["per_step"][-1]["qpos_target14"][:] = -77
    snapshot = environment.qpos_history
    snapshot[:] = -55
    assert environment.qpos_history[-1, 0] == 21
    rpc_client.limit = 24
    environment.chunk_step(np.zeros((16, 14)))
    np.testing.assert_array_equal(environment.qpos_history[-3:, 0], [22, 23, 24])
    before = environment.qpos_history
    environment.render_camera("head")
    np.testing.assert_array_equal(environment.qpos_history, before)
    environment.reset()
    np.testing.assert_array_equal(environment.qpos_history, np.zeros((1, 14)))


def test_legacy_feedback_does_not_fabricate_history():
    rpc_client = FeedbackRPC()
    rpc_client.with_history = False
    environment = RoboTwinEnvClient(rpc_client, expected_meta={"seed": 7})
    environment.chunk_step(np.zeros((3, 16)), action_type="ee")
    assert environment.last_info["executed_actions"] == 3
    with pytest.raises(RuntimeError, match="per-step qpos"):
        _ = environment.qpos_history


@pytest.mark.parametrize("operation", ["step", "chunk_step", "reset"])
def test_failed_mutation_invalidates_history(monkeypatch, operation):
    rpc_client = FeedbackRPC()
    environment = RoboTwinEnvClient(rpc_client, expected_meta={"seed": 7})

    def fail(*args, **kwargs):
        raise TimeoutError("execution outcome unknown")

    monkeypatch.setattr(rpc_client, "call", fail)
    with pytest.raises(TimeoutError):
        if operation == "reset":
            environment.reset()
        else:
            getattr(environment, operation)(np.zeros(14))
    with pytest.raises(RuntimeError):
        _ = environment.qpos_history


@pytest.mark.parametrize("operation", ["step", "chunk_step", "reset"])
def test_invalid_feedback_blocks_history_until_reset(monkeypatch, operation):
    rpc_client = FeedbackRPC()
    environment = RoboTwinEnvClient(rpc_client, expected_meta={"seed": 7})
    original_info = rpc_client.info

    def invalid_info(states=()):
        info = original_info(states)
        state = info["per_step"][-1] if states else info["robot_state"]
        state["qpos_target14"] = ["bad"] * 14
        return info

    with monkeypatch.context() as patch:
        patch.setattr(rpc_client, "info", invalid_info)
        with pytest.raises(ValueError):
            if operation == "reset":
                environment.reset()
            else:
                actions = np.zeros((2, 14)) if operation == "chunk_step" else np.zeros(14)
                getattr(environment, operation)(actions)
    environment.step(np.zeros(14))
    with pytest.raises(RuntimeError, match="Complete history is unavailable"):
        _ = environment.qpos_history
    environment.reset()
    np.testing.assert_array_equal(environment.qpos_history, np.zeros((1, 14)))


@pytest.mark.parametrize("backend", ["fast-wam", "uniwam"])
def test_analytic_intervention_is_in_next_policy_request(backend):
    rpc_client = FeedbackRPC()
    environment = RoboTwinEnvClient(rpc_client, expected_meta={"seed": 7})
    histories = []
    instructions = []

    def infer(obs):
        histories.append(obs["qpos_history"])
        instructions.append(obs["task_language"])
        return np.zeros((16, 14))

    primitives = RoboTwinPrimitives(
        env=environment,
        model=SimpleNamespace(predict=infer, action_type="qpos", history_length=16),
        seed=7,
        check_cancelled=lambda: None,
        policy_kind="wam",
        policy_backend=backend,
    )
    primitives.wam_act(max_chunks=1)
    primitives.apply_qpos_updates([{"arm": "left", "gripper": 1.0}])
    primitives.wam_act(prompt="a proposed subtask", max_chunks=2)
    result = primitives.wam_act(max_chunks=1)
    np.testing.assert_array_equal(histories[1][:, 0], np.arange(2, 18))
    np.testing.assert_array_equal(histories[2][:, 0], np.arange(18, 34))
    np.testing.assert_array_equal(histories[3][:, 0], np.arange(34, 50))
    assert rpc_client.count == 65
    assert instructions == [rpc_client.info()["instruction"], "a proposed subtask", "a proposed subtask", rpc_client.info()["instruction"]]
    assert result.data["prompt"] == rpc_client.info()["instruction"]
