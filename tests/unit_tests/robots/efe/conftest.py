# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 _restore_efe_environment、efe_client 等夹具。

Offline service double for EFE integration contracts."""

from __future__ import annotations
import os
from collections.abc import Iterator
import pytest
from tests.unit_tests.robots.efe.efe_support import FakeEfeClient


@pytest.fixture(autouse=True)
def _restore_efe_environment() -> Iterator[None]:
    """清除单次 CLI 遗留的工作目录环境设置。"""
    names = ("HARNESSVLA_REPO_ROOT", "CODEX_HOME")
    original_environment = {name: os.environ.get(name) for name in names}
    try:
        yield
    finally:
        for name, value in original_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.fixture
def efe_client() -> FakeEfeClient:
    """返回提供公开能力和本体状态的替代服务。"""
    return FakeEfeClient()
