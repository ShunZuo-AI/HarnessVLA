# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证环境、感知、动作模型等真实组件。"""

import time
from contextlib import closing
import numpy as np
import pytest
from environments.simulation.robotwin.register_robot_environment import get_robot_spec, robotwin_camera_names
from tests.e2e_tests.environment_test_helpers import parse_runtime_args, publish_check, require_array, runtime_phase
from tests.e2e_tests.robotwin.robotwin_test_scenario import RoboTwinScenario


def test_environment_component(robotwin_scenario: RoboTwinScenario) -> None:
    _, _, result = robotwin_scenario.environment
    publish_check("robotwin_environment_component", result)


def test_lingbot_component(robotwin_scenario: RoboTwinScenario) -> None:
    _, result = robotwin_scenario.lingbot
    publish_check("lingbot_component", result)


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
            observation = {
                "views": {name: {"rgb": environment.render_camera(name)} for name in robotwin_camera_names},
                "robot_state": environment.last_info["robot_state"],
                "task_language": environment.get_task_language(),
            }
            started = time.perf_counter()
            actions = require_array(model.predict(observation), "WAM actions", ndim=2, last_dim=14)
            record_property("inference_seconds", time.perf_counter() - started)
            assert actions.shape == (caps["chunk_size"], 14)
            assert model.action_type == "qpos"
            np.save(tmp_path / "actions.npy", actions)
            *_, info = environment.chunk_step(actions, action_type=model.action_type)
            assert info["executed_actions"] > 0
            require_array(info["robot_state"]["qpos_target14"], "next joints", ndim=1, last_dim=14)
            record_property("executed_actions", info["executed_actions"])
            record_property("native_success", info["episode_status"]["eval_success"])
            model.reset()
