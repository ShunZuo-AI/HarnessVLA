# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证环境、感知、动作模型等真实组件。"""

from tests.e2e_tests.environment_test_helpers import publish_check
from tests.e2e_tests.robocasa.robocasa_test_scenario import RoboCasaScenario


def test_environment_component(robocasa_scenario: RoboCasaScenario) -> None:
    environment_result = robocasa_scenario.environment
    publish_check("robocasa_environment_component", environment_result)


def test_rldx_component(robocasa_scenario: RoboCasaScenario) -> None:
    rldx_result = robocasa_scenario.rldx
    publish_check("robocasa_rldx_component", rldx_result)
