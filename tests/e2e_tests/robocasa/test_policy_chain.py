# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证公开 CLI 到动作执行、记录和退出的完整链路。"""

from tests.e2e_tests.environment_test_helpers import publish_check
from tests.e2e_tests.robocasa.robocasa_test_scenario import RoboCasaScenario


def test_policy_chain(robocasa_scenario: RoboCasaScenario) -> None:
    policy_chain_result = robocasa_scenario.policy_chain
    publish_check("robocasa_policy_chain", policy_chain_result)
