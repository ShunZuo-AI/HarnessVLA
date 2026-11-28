# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证公开 CLI 到动作执行、记录和退出的完整链路。"""

import json
import pytest
from tests.e2e_tests.environment_test_helpers import ScriptedToolCall, publish_check, run_scripted_policy_chain
from tests.e2e_tests.robotwin.robotwin_test_scenario import RoboTwinScenario


def test_policy_chain(robotwin_scenario: RoboTwinScenario) -> None:
    publish_check("robotwin_policy_chain", robotwin_scenario.policy_chain)


@pytest.mark.timeout(1200)
def test_wam_policy_chain(wam_argv, tmp_path, record_property) -> None:
    result = run_scripted_policy_chain(
        robot="robotwin",
        robot_argv=wam_argv,
        output_dir=tmp_path / "chain",
        action=ScriptedToolCall("wam_act", {"max_chunks": 2}),
        action_count_field="executed_steps",
    )
    assert result["status"] == "passed"
    recorded_states = json.loads((tmp_path / "chain" / "states.json").read_text())["steps"]
    verdict = recorded_states[-1]["result"]
    record_property("native_success", verdict["episode_status"]["eval_success"])
    record_property("executed_steps", verdict["executed_steps"])
