# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 robocasa_scenario 等夹具。"""

import os
from pathlib import Path
import pytest
from tests.e2e_tests.robocasa.robocasa_test_scenario import RoboCasaScenario


@pytest.fixture(scope="session")
def robocasa_scenario() -> RoboCasaScenario:
    output_dir = Path(os.environ["HARNESSVLA_E2E_OUTPUT_DIR"])
    return RoboCasaScenario(output_dir)
