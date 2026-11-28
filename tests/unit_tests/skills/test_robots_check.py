# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证机器人注册和依赖检查。"""

from __future__ import annotations
import runpy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
robots_check = runpy.run_path(str(REPO_ROOT / ".agents/skills/robots/check_robots_changes.py"))


def test_real_repo_passes_exports_lazy_imports_packaging_and_e2e_targets():
    for package in (REPO_ROOT / "environments").glob("*/*/__init__.py"):
        rel = package.parent.relative_to(REPO_ROOT).as_posix()
        assert robots_check["check_exports"](rel, REPO_ROOT) == []
        for entry in (f"{rel}/__init__.py", f"{rel}/robot_spec.py", f"{rel}/register_robot_environment.py"):
            if (REPO_ROOT / entry).is_file():
                assert robots_check["check_lazy_imports"](entry, REPO_ROOT) == []
    assert robots_check["check_packaging"](REPO_ROOT) == []
    assert robots_check["check_e2e_targets"](REPO_ROOT) == []


def test_check_exports_handles_direct_and_lazy_getattr_and_flags_missing(tmp_path):
    direct = tmp_path / "robots" / "direct"
    direct.mkdir(parents=True)
    (direct / "__init__.py").write_text("from robots.direct.spec import get_robot_spec, get_toolkit\n", encoding="utf-8")
    assert robots_check["check_exports"]("robots/direct", tmp_path) == []

    lazy = tmp_path / "robots" / "lazy"
    lazy.mkdir(parents=True)
    (lazy / "__init__.py").write_text("__all__ = ['get_robot_spec', 'get_toolkit']\ndef __getattr__(name): ...\n", encoding="utf-8")
    assert robots_check["check_exports"]("robots/lazy", tmp_path) == []

    broken = tmp_path / "robots" / "broken"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("def get_robot_spec(): ...\n", encoding="utf-8")
    findings = robots_check["check_exports"]("robots/broken", tmp_path)
    assert len(findings) == 1
    assert "get_toolkit" in findings[0].message


def test_check_lazy_imports_allows_function_and_type_checking_imports(tmp_path):
    mod = tmp_path / "robots" / "demo" / "robot_spec.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\ndef build():\n    import mujoco\n    return mujoco\n", encoding="utf-8"
    )
    assert robots_check["check_lazy_imports"]("robots/demo/robot_spec.py", tmp_path) == []

    mod.write_text("import torch\nfrom mujoco import MjModel\n", encoding="utf-8")
    findings = robots_check["check_lazy_imports"]("robots/demo/robot_spec.py", tmp_path)
    assert [finding.line for finding in findings] == [1, 2]
    assert all(finding.rule == "robots/lazy-import" for finding in findings)


def test_check_packaging_catches_unpinned_git_unknown_conflict_and_missing_include(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        """
[project.optional-dependencies]
demo = ["pkg @ git+https://github.com/example/pkg.git"]

[tool.uv]
conflicts = [[{ extra = "demo" }, { extra = "ghost" }]]

[tool.setuptools.packages.find]
include = ["harnessvla*"]
""",
        encoding="utf-8",
    )
    findings = robots_check["check_packaging"](tmp_path)
    messages = [finding.message for finding in findings]
    assert any("unpinned git dependency" in message for message in messages)
    assert any("unknown extra 'ghost'" in message for message in messages)
    assert any("missing 'environments'" in message for message in messages)


def test_check_e2e_targets_catches_workflow_runner_drift(tmp_path):
    runner = tmp_path / "tests" / "e2e_tests" / "run_gpu_suite.sh"
    runner.parent.mkdir(parents=True)
    runner.write_text('case "$target" in\n  libero-pro)\n    ;;\n  robocasa)\n    ;;\nesac\n', encoding="utf-8")
    workflow = tmp_path / ".github" / "workflows" / "embodied-gpu-e2e.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(
        """
on:
  workflow_dispatch:
    inputs:
      target:
        options:
          - libero-pro
jobs:
  comment-request:
    if: contains(fromJSON('["/ci-libero-pro", "/ci-robotwin"]'), body)
""",
        encoding="utf-8",
    )
    findings = robots_check["check_e2e_targets"](tmp_path)
    assert len(findings) == 2
    assert all(finding.rule == "robots/e2e-targets" for finding in findings)
