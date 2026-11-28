# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证环境、感知、动作模型等真实组件。"""

import time
from contextlib import closing
import numpy as np
import pytest
from environments.simulation.libero.register_robot_environment import get_robot_spec
from tests.e2e_tests.environment_test_helpers import parse_runtime_args, publish_check, require_array, runtime_phase
from tests.e2e_tests.libero.libero_test_scenario import LiberoScenario


def test_environment_component(libero_scenario: LiberoScenario) -> None:
    _, result = libero_scenario.environment
    publish_check("libero_environment_component", result)


def test_environment_action(libero_scenario: LiberoScenario) -> None:
    publish_check("libero_environment_action", libero_scenario.environment_action)


def test_pi05_component(libero_scenario: LiberoScenario) -> None:
    if libero_scenario.variant != "pro":
        pytest.skip("shared Pi0.5 component is covered by LIBERO-PRO")
    _, result = libero_scenario.pi05
    publish_check("pi05_component", result)


def test_sam3_component(libero_scenario: LiberoScenario) -> None:
    if libero_scenario.variant != "pro":
        pytest.skip("shared SAM3 component is covered by LIBERO-PRO")
    publish_check("sam3_component", libero_scenario.sam3)


def test_move_to_yaw_component(libero_scenario: LiberoScenario) -> None:
    publish_check("libero_move_to_yaw", libero_scenario.move_to_yaw)


@pytest.mark.timeout(1200)
def test_wam_component(wam_argv, tmp_path, record_property) -> None:
    robot_spec = get_robot_spec()
    runtime_args = parse_runtime_args(robot_spec, wam_argv)
    with runtime_phase(robot_spec, runtime_args, tmp_path, {"env", "wam"}) as runtime:
        environment = runtime["env"]
        with closing(runtime["model"]) as model:
            caps = model.wam.model_meta
            record_property("checkpoint", caps["checkpoint"])
            environment.reset()
            model.reset()
            raw = {**environment.raw_obs(), "task_descriptions": environment.get_task_language()}
            started = time.perf_counter()
            actions = require_array(model.predict(raw), "WAM actions", ndim=2, last_dim=7)
            record_property("inference_seconds", time.perf_counter() - started)
            assert actions.shape == (caps["chunk_size"], 7)
            np.save(tmp_path / "actions.npy", actions)
            observation, *_ = environment.chunk_step(actions)
            require_array(observation["main_images"], "next image", ndim=3, last_dim=3)
            record_property("native_success", environment.terminated)
            record_property("truncated", environment.truncated)
            model.reset()


@pytest.mark.timeout(1200)
def test_environment_horizon_excludes_settling(wam_argv, tmp_path) -> None:
    robot_spec = get_robot_spec()
    runtime_args = parse_runtime_args(robot_spec, wam_argv)
    with runtime_phase(robot_spec, runtime_args, tmp_path, {"env"}) as runtime:
        environment = runtime["env"]
        environment.reset()
        action = np.zeros(7, dtype=np.float32)
        action[-1] = -1
        for step in range(runtime_args.max_episode_steps):
            environment.step(action)
            assert not environment.terminated
            assert environment.truncated == (step == runtime_args.max_episode_steps - 1)
