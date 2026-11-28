# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证随机种子与任务指令的对应关系。

Regression tests for RoboTwin exact-seed language initialization."""

from __future__ import annotations
from threading import Lock
from types import SimpleNamespace
import numpy as np
import pytest

torch = pytest.importorskip("torch")
rlinf_robotwin = pytest.importorskip("rlinf.envs.sim.robotwin.robotwin_env")
harnessvla_robotwin = pytest.importorskip("environments.simulation.robotwin.robot_connection_and_control.simulated_task_environment")
harnessvla_env_server = pytest.importorskip("environments.simulation.robotwin.robot_connection_and_control.robot_command_server")
RoboTwinEnv = rlinf_robotwin.RoboTwinEnv
RoboTwinAgentEnv = harnessvla_robotwin.RoboTwinAgentEnv
RoboTwinEnvFacade = harnessvla_env_server.RoboTwinEnvFacade


class FakeRobotEnvironment:
    def __init__(self, *, actual_seed: int, instruction: str):
        self.actual_seed = actual_seed
        self.instruction = instruction
        self.calls: list[tuple] = []

    def reset(self, *, env_idx, env_seeds):
        self.calls.append(("reset", list(env_idx), list(env_seeds)))
        observation = {"head_camera": np.zeros((1, 2, 2, 3), dtype=np.uint8)}
        info = {"episode_status": {"eval_success": False, "take_action_cnt": 0, "step_lim": 10000, "actual_seed": self.actual_seed}}
        return observation, info

    def get_task_language(self, env_id):
        self.calls.append(("get_task_language", env_id))
        return self.instruction

    def set_task_language(self, instruction, env_id):
        self.calls.append(("set_task_language", instruction, env_id))
        self.instruction = instruction


class FakeTask:
    def __init__(self, instruction: str):
        self.instruction = instruction

    def set_instruction(self, instruction: str):
        self.instruction = instruction


def agent_env(*, initial_env_seeds, num_envs=1):
    environment = RoboTwinAgentEnv.__new__(RoboTwinAgentEnv)
    environment.cfg = {"initial_env_seeds": initial_env_seeds}
    environment.num_envs = num_envs
    environment.seed = 7
    return environment


def test_requested_seeds_initialize_vector_env_and_language_prewalk():
    environment = agent_env(initial_env_seeds=[100003, 100007], num_envs=2)

    environment._init_reset_state_ids()

    assert torch.equal(environment.reset_state_ids, torch.tensor([100003, 100007]))
    assert environment.success_seeds is None
    assert environment._current_seed_index == 0


def test_initial_seed_count_must_match_environment_count():
    environment = agent_env(initial_env_seeds=[100003], num_envs=2)

    with pytest.raises(ValueError, match="expected 2, got 1"):
        environment._init_reset_state_ids()


def test_initialization_falls_back_to_rlinf_without_requested_seeds(monkeypatch):
    environment = agent_env(initial_env_seeds=None)
    calls = []

    monkeypatch.setattr(RoboTwinEnv, "_init_reset_state_ids", lambda self: calls.append(self))

    environment._init_reset_state_ids()

    assert calls == [environment]


def test_standard_evaluation_rebinds_language_from_seed_table():
    environment = FakeRobotEnvironment(actual_seed=100003, instruction="stale prewalk language")
    facade = RoboTwinEnvFacade(environment, metadata={"seed": 100003, "task_name": "adjust_bottle", "task_config": "demo_randomized"})

    _, info = facade.reset()

    expected = "Pick the medium green bottle upright from the table"
    assert environment.calls == [("reset", [0], [100003]), ("set_task_language", expected, 0), ("get_task_language", 0)]
    assert info["instruction"] == expected
    assert info["instruction_source"] == "evaluation_seed_table"


def test_seed_outside_evaluation_table_keeps_native_language():
    environment = FakeRobotEnvironment(actual_seed=999999, instruction="native custom language")
    facade = RoboTwinEnvFacade(environment, metadata={"seed": 999999, "task_name": "adjust_bottle", "task_config": "demo_randomized"})

    _, info = facade.reset()

    assert environment.calls == [("reset", [0], [999999]), ("get_task_language", 0)]
    assert info["instruction"] == "native custom language"
    assert info["instruction_source"] == "native"


def test_rebound_language_updates_all_native_instruction_stores():
    task = FakeTask("stale task language")
    sub_env = SimpleNamespace(lock=Lock(), instruction="stale sub-env language", args={"instruction": "stale args language"}, task=task)
    env = RoboTwinAgentEnv.__new__(RoboTwinAgentEnv)
    env._sub_env = lambda env_id: sub_env

    env.set_task_language("published evaluation language")

    assert sub_env.instruction == "published evaluation language"
    assert sub_env.args["instruction"] == "published evaluation language"
    assert task.instruction == "published evaluation language"


@pytest.mark.parametrize("left_joints,right_joints", [(6, 6), (7, 4)])
def test_action_spec_uses_native_robot_layout(left_joints, right_joints):
    robot = SimpleNamespace(
        get_left_arm_jointState=lambda: [0.0] * left_joints + [1.0],
        get_right_arm_jointState=lambda: [0.0] * right_joints + [1.0],
        get_left_ee_pose=lambda: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        get_right_ee_pose=lambda: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    )
    environment = RoboTwinAgentEnv.__new__(RoboTwinAgentEnv)
    environment.venv = SimpleNamespace(envs=[SimpleNamespace(lock=Lock(), task=SimpleNamespace(robot=robot))])
    specifications = RoboTwinEnvFacade(environment, metadata={}).get_action_spec()
    assert len(specifications["qpos"]["low"]) == left_joints + right_joints + 2
    assert specifications["qpos"]["low"][left_joints] == 0.0
    assert specifications["qpos"]["high"][-1] == 1.0
    assert len(specifications["ee"]["low"]) == 16


@pytest.mark.parametrize("action_type,dimension", [("qpos", 14), ("ee", 16)])
def test_chunk_reports_each_executed_state_without_rendering(action_type, dimension):
    task = SimpleNamespace(take_action_cnt=0, step_lim=3, ep_num=7, eval_success=False)
    task.robot = SimpleNamespace(
        get_left_arm_jointState=lambda: [float(task.take_action_cnt)] * 7, get_right_arm_jointState=lambda: [float(task.take_action_cnt)] * 7
    )

    def take_action(action, *, action_type):
        task.take_action_cnt += 1

    task.take_action = take_action
    environment = RoboTwinAgentEnv.__new__(RoboTwinAgentEnv)
    environment.record_metrics = False
    environment.venv = SimpleNamespace(envs=[SimpleNamespace(lock=Lock(), task=task)], get_obs=lambda: {})
    environment._extract_obs_image = lambda obs: obs
    environment._robot_state = lambda sub: {"qpos_target14": environment._qpos_target14(sub)}
    _, _, _, truncated, step_infos = environment.chunk_step(np.full((8, dimension), -99.0), action_type=action_type)
    info = step_infos[0]
    assert info["executed_actions"] == 3
    assert truncated[0, -1]
    np.testing.assert_array_equal(np.stack([step["qpos_target14"] for step in info["per_step"]]), np.repeat(np.arange(1, 4)[:, None], 14, axis=1))
