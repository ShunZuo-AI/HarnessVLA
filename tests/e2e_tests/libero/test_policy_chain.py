# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证公开 CLI 到动作执行、记录和退出的完整链路。"""

import json
import pytest
from tests.e2e_tests.environment_test_helpers import ScriptedToolCall, publish_check, run_scripted_policy_chain
from tests.e2e_tests.libero.libero_test_scenario import LiberoScenario


def test_policy_chain(libero_scenario: LiberoScenario) -> None:
    if libero_scenario.variant != "pro":
        pytest.skip("shared LIBERO policy chain is covered by LIBERO-PRO")
    publish_check("libero_policy_chain", libero_scenario.policy_chain)


@pytest.mark.timeout(1200)
def test_wam_policy_chain(wam_argv, tmp_path, record_property) -> None:
    result = run_scripted_policy_chain(
        robot="libero", robot_argv=wam_argv, output_dir=tmp_path / "chain", action=ScriptedToolCall("wam_act", {"max_chunks": 4}), action_count_field="chunks"
    )
    assert result["status"] == "passed"
    assert list((tmp_path / "chain" / "agentview_high.png").glob("*.png"))
    recorded_states = json.loads((tmp_path / "chain" / "states.json").read_text())["steps"]
    final = recorded_states[-1]
    verdict = final["result"]
    assert verdict["success"] == verdict["terminated"] == final["terminated"]
    assert verdict["truncated"] == final["truncated"]
    assert verdict["terminated"] or verdict["truncated"]
    record_property("native_success", verdict["success"])
    record_property("chunks", verdict["chunks"])
