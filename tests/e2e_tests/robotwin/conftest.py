# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 wam_argv、robotwin_scenario 等夹具。"""

import os
from pathlib import Path
import pytest
from tests.e2e_tests.robotwin.robotwin_test_scenario import RoboTwinScenario


@pytest.fixture
def wam_argv() -> list[str]:
    model_endpoint = os.getenv("HARNESSVLA_FAST_WAM_ROBOTWIN_ENDPOINT")
    if not model_endpoint or not os.getenv("ROBOTWIN_ASSETS_PATH"):
        pytest.skip("requires HARNESSVLA_FAST_WAM_ROBOTWIN_ENDPOINT and ROBOTWIN_ASSETS_PATH")
    return [
        "--task-name",
        "beat_block_hammer",
        "--seed",
        "100000",
        "--task-config",
        "demo_randomized",
        "--max-episode-steps",
        "64",
        "--am-backend",
        "fast-wam",
        "--am-endpoint",
        model_endpoint,
    ]


@pytest.fixture(scope="session")
def robotwin_scenario() -> RoboTwinScenario:
    return RoboTwinScenario(Path(os.environ["HARNESSVLA_E2E_OUTPUT_DIR"]))
