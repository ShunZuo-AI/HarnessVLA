# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 vla_backend 等夹具。

Model selection for the opt-in RoboDojo component and CLI checks."""

import os
import pytest


@pytest.fixture
def vla_backend():
    policy_backend = os.environ.get("HARNESSVLA_ROBODOJO_VLA_BACKEND", "vpp2")
    if policy_backend not in {"vpp2", "awomo05"}:
        pytest.fail(f"Unknown RoboDojo VLA backend: {policy_backend}")
    model_path = "VPP2_MODEL_PATH" if policy_backend == "vpp2" else "AWOMO05_MODEL_PATH"
    if not (os.environ.get(model_path) or os.environ.get("HARNESSVLA_ROBODOJO_VLA_ENDPOINT")):
        pytest.skip(f"requires {model_path} or HARNESSVLA_ROBODOJO_VLA_ENDPOINT")
    return policy_backend
