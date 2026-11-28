# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证真实 π0.5、SAM3、RoboDojo 的公开 CLI 动作链。

Opt-in real Pi0.5/SAM3 action chain through the public RoboDojo CLI."""

import os
from pathlib import Path
import pytest
from tests.e2e_tests.environment_test_helpers import ScriptedToolCall, publish_check, run_scripted_policy_chain

pytestmark = [
    pytest.mark.timeout(2400),
    pytest.mark.skipif(os.environ.get("HARNESSVLA_RUN_ROBODOJO_INTEGRATION") != "1", reason="requires a reserved GPU, RoboDojo assets, Pi0.5 and SAM3 weights"),
]


def test_pi05_policy_chain():
    output = Path(os.environ["HARNESSVLA_E2E_OUTPUT_DIR"]) / "pi05-policy-chain"
    policy_chain_result = run_scripted_policy_chain(
        robot="robodojo",
        robot_argv=["--task", "stack_blocks", "--seed", "0", "--layout", "0", "--am-backend", "pi05"],
        output_dir=output,
        action=ScriptedToolCall("pi05_act", {"instruction": "Stack the three blocks.", "chunks": 1}),
        action_count_field="executed_actions",
        before_action_calls=(ScriptedToolCall("view_env_state", {"step": 0}), ScriptedToolCall("segment", {"text_prompt": "block", "step": 0})),
        include_images=True,
    )
    assert policy_chain_result["post_action_new_image_count"] > 0, policy_chain_result
    publish_check("robodojo_pi05_policy_chain", policy_chain_result)
