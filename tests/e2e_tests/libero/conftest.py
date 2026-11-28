# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 wam_argv、libero_scenario 等夹具。"""

import os
from pathlib import Path
import pytest
from tests.e2e_tests.libero.libero_test_scenario import LiberoScenario


@pytest.fixture(params=["cosmos-policy", "cosmos3", "fast-wam"])
def wam_argv(request) -> list[str]:
    """选择预置工作环境，无需模型权重。"""
    from environments.simulation.libero.robot_tasks.select_task_suite import suite_variant

    backend = request.param
    variable = {"cosmos-policy": "HARNESSVLA_COSMOS_ENDPOINT", "cosmos3": "HARNESSVLA_COSMOS3_ENDPOINT", "fast-wam": "HARNESSVLA_FAST_WAM_ENDPOINT"}[backend]
    model_endpoint = os.getenv(variable)
    if not model_endpoint:
        pytest.skip(f"requires {variable} and LIBERO assets")
    suite = os.getenv("HARNESSVLA_WAM_SUITE", "libero_spatial")
    return [
        "--suite",
        suite,
        "--task",
        "0",
        "--seed",
        "0",
        "--libero-type",
        suite_variant(suite),
        "--max-episode-steps",
        "32",
        "--am-backend",
        backend,
        "--am-endpoint",
        model_endpoint,
    ]


@pytest.fixture(scope="session")
def libero_scenario() -> LiberoScenario:
    return LiberoScenario(variant=os.environ["HARNESSVLA_LIBERO_VARIANT"], output_dir=Path(os.environ["HARNESSVLA_E2E_OUTPUT_DIR"]))
