#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 检查代码 lint、包结构、文件头、测试布局和 shell 语法。
"""检查代码规范、包结构、版权和脚本语法。"""

from __future__ import annotations
import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route_project_checks as route  # noqa: E402

header = re.compile(r"# Copyright (\d{4}) The (?:HarnessVLA|RPent) Authors\.")
package_roots = ("harnessvla", "environments", "toolkits")


def check_pre_commit(paths: list[str]) -> list[route.Finding]:
    """对修改文件运行 pre-commit 或 Ruff。"""
    if shutil.which("pre-commit"):
        result = subprocess.run(["pre-commit", "run", "--files", *paths], cwd=route.REPO_ROOT, capture_output=True, text=True)
        if result.returncode == 0:
            return []
        print(result.stdout + result.stderr)
        return [
            route.Finding(
                "major", ".pre-commit-config.yaml", None, "code/pre-commit", "pre-commit failed on the changed files (output above); fix what it reports"
            )
        ]

    py_paths = [path for path in paths if path.endswith(".py")]
    if py_paths and shutil.which("ruff"):
        findings: list[route.Finding] = []
        check_res = subprocess.run(["ruff", "check", "--preview", *py_paths], cwd=route.REPO_ROOT, capture_output=True, text=True)
        if check_res.returncode != 0:
            print(check_res.stdout + check_res.stderr)
            findings.append(
                route.Finding("major", "pyproject.toml", None, "code/pre-commit", "ruff check --preview failed on changed Python files (output above)")
            )
        fmt_res = subprocess.run(["ruff", "format", "--check", *py_paths], cwd=route.REPO_ROOT, capture_output=True, text=True)
        if fmt_res.returncode != 0:
            print(fmt_res.stdout + fmt_res.stderr)
            findings.append(
                route.Finding("major", "pyproject.toml", None, "code/pre-commit", "ruff format --check failed on changed Python files (output above)")
            )
        return findings

    print("skipped: pre-commit (and ruff) not installed (uv pip install pre-commit==4.6.2)")
    return []


def check_init(root: Path | None = None) -> list[route.Finding]:
    """检查 Python 包目录是否包含初始化文件。"""
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    for pkg in package_roots:
        pkg_dir = base / pkg
        if not pkg_dir.is_dir():
            continue
        for directory in sorted([pkg_dir, *(p for p in pkg_dir.rglob("*") if p.is_dir())]):
            if "__pycache__" in directory.parts:
                continue
            if any(directory.glob("*.py")) and not (directory / "__init__.py").is_file():
                findings.append(route.Finding("major", directory.relative_to(base).as_posix(), None, "code/init", "has Python files but no __init__.py"))
    return findings


def check_header(path: str, root: Path | None = None) -> list[route.Finding]:
    """检查新增 Python 文件的版权声明。"""
    base = root or route.REPO_ROOT
    head = (base / path).read_text(encoding="utf-8").splitlines()[:5]
    years = [m[1] for line in head if (m := header.match(line))]
    if not years:
        return [
            route.Finding(
                "major", path, 1, "code/license", "new file without '# Copyright <year> The RPent Authors.'; a vendored file keeps its upstream header"
            )
        ]
    year = str(datetime.date.today().year)
    if years[0] != year:
        return [route.Finding("minor", path, 1, "code/license", f"new file carries {years[0]}; use {year} unless it moved from another path")]
    return []


def check_test_layout(change: route.Change) -> list[route.Finding]:
    """检查新增测试是否与生产模块目录对应。"""
    if change.status == "A" and re.fullmatch(r"tests/unit_tests/test_\w+\.py", change.path):
        return [
            route.Finding(
                "minor",
                change.path,
                None,
                "code/test-layout",
                "new test file directly under tests/unit_tests/; mirror the component under tests/unit_tests/{harnessvla,robots,toolkits,calibration_tools,skills}/",
            )
        ]
    return []


def check_shell_syntax(path: str, root: Path | None = None) -> list[route.Finding]:
    """检查修改的 shell 脚本能否通过语法解析。"""
    base = root or route.REPO_ROOT
    result = subprocess.run(["bash", "-n", path], cwd=base, capture_output=True, text=True)
    if result.returncode == 0:
        return []
    return [route.Finding("critical", path, None, "code/shell-syntax", result.stderr.strip())]


def main(argv: list[str] | None = None) -> int:
    command_line_options = route.check_parser(__doc__.splitlines()[0]).parse_args(argv)
    changes = route.select("code", command_line_options).changes
    present = [c for c in changes if c.status != "D"]
    findings = check_pre_commit([c.path for c in present]) if present else []
    if any(c.path.startswith(tuple(f"{r}/" for r in package_roots)) for c in changes):
        findings += check_init()
    for change in present:
        if change.status == "A" and change.path.endswith(".py"):
            findings += check_header(change.path)
        findings += check_test_layout(change)
        if change.path.endswith(".sh"):
            findings += check_shell_syntax(change.path)
    return route.report("code", findings)


if __name__ == "__main__":
    raise SystemExit(main())
