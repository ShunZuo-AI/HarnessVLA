#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 检查机器人导出、惰性导入、可选依赖与 GPU 测试配置。
"""检查机器人接入、可选依赖和 GPU 测试配置。"""

from __future__ import annotations
import ast
import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route_project_checks as route  # noqa: E402

pyproject = "pyproject.toml"
gpu_runner = "tests/e2e_tests/run_gpu_suite.sh"
gpu_workflow = ".github/workflows/embodied-gpu-e2e.yml"

required_exports = ("get_robot_spec", "get_toolkit")

# Heavyweight optional dependencies that must be imported lazily inside
# functions/branches rather than at top level in robot entry modules.
optional_roots = frozenset({
    "curobo",
    "cv2",
    "franky",
    "franky_control",
    "isaacsim",
    "lerobot",
    "libero",
    "liberopro",
    "mujoco",
    "omni",
    "openpi",
    "pyrealsense2",
    "rlinf",
    "robocasa",
    "robosuite",
    "rospy",
    "sam3",
    "torch",
    "torchvision",
    "transformers",
})

git_url = re.compile(r"git\+https?://[^\s;]+")
git_pin = re.compile(r"@[^\s;]+$")


def is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def top_level_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """列出模块顶层导入的位置和包名。"""
    found: list[tuple[int, str]] = []

    def visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    found.append((stmt.lineno, alias.name.split(".")[0]))
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level == 0 and stmt.module:
                    found.append((stmt.lineno, stmt.module.split(".")[0]))
            elif isinstance(stmt, ast.If):
                if not is_type_checking_guard(stmt.test):
                    visit(stmt.body)
                visit(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                visit(stmt.body)
                for handler in stmt.handlers:
                    visit(handler.body)
                visit(stmt.orelse)
                visit(stmt.finalbody)

    visit(tree.body)
    return found


def exported_names(tree: ast.Module) -> set[str]:
    """收集直接定义、导入和声明导出的名称。"""
    names: set[str] = set()
    has_getattr = False
    all_names: set[str] = set()
    const_sequences: dict[str, set[str]] = {}

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
            if stmt.name == "__getattr__":
                has_getattr = True
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    continue
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    vals = {elt.value for elt in stmt.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)}
                    const_sequences[target.id] = vals
                    if target.id == "__all__":
                        all_names.update(vals)
                elif (
                    target.id == "__all__"
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "list"
                    and len(stmt.value.args) == 1
                    and isinstance(stmt.value.args[0], ast.Name)
                ):
                    all_names.update(const_sequences.get(stmt.value.args[0].id, set()))

    if has_getattr:
        names.update(all_names)
    return names


def check_exports(robot_dir: str, root: Path | None = None) -> list[route.Finding]:
    """检查机器人包是否导出配置和工具集工厂。"""
    base = root or route.REPO_ROOT
    init_rel = f"{robot_dir}/__init__.py"
    init_path = base / init_rel
    if not init_path.is_file():
        return [route.Finding("major", robot_dir, None, "robots/exports", "robot package is missing __init__.py exposing get_robot_spec and get_toolkit")]
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=init_rel)
    except SyntaxError as exception:
        return [route.Finding("critical", init_rel, exception.lineno, "robots/exports", str(exception))]
    exported = exported_names(tree)
    missing = [name for name in required_exports if name not in exported]
    if not missing:
        return []
    return [
        route.Finding(
            "major",
            init_rel,
            None,
            "robots/exports",
            f"robot package __init__.py does not expose {', '.join(missing)}; harnessvla.environment_runtime.discover_robot_environments requires both factories",
        )
    ]


def check_lazy_imports(rel: str, root: Path | None = None) -> list[route.Finding]:
    """检查入口模块是否提前加载可选依赖。"""
    base = root or route.REPO_ROOT
    path = base / rel
    if not path.is_file():
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except SyntaxError:
        return []
    findings: list[route.Finding] = []
    for lineno, pkg in top_level_imports(tree):
        if pkg not in optional_roots:
            continue
        findings.append(
            route.Finding(
                "major",
                rel,
                lineno,
                "robots/lazy-import",
                f"top-level import of optional dependency {pkg!r}; import it "
                "inside the function or branch that uses it so robot discovery "
                "and CLI help work without this extra installed",
            )
        )
    return findings


def check_packaging(root: Path | None = None) -> list[route.Finding]:
    """校验可选依赖、版本约束和包发现配置。"""
    if tomllib is None:
        print("skipped: pyproject.toml check needs tomllib (Python 3.11+) or tomli")
        return []
    base = root or route.REPO_ROOT
    pyproject_path = base / pyproject
    if not pyproject_path.is_file():
        return []
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    findings: list[route.Finding] = []

    extras = data.get("project", {}).get("optional-dependencies", {})
    for extra_name, dependencies in extras.items():
        for dependency in dependencies:
            match = git_url.search(dependency)
            if match and not git_pin.search(match.group(0)):
                findings.append(
                    route.Finding(
                        "major",
                        pyproject,
                        None,
                        "robots/packaging",
                        f"extra {extra_name!r} has unpinned git dependency {dependency!r}; pin to @<commit|tag|branch>",
                    )
                )

    conflicts = data.get("tool", {}).get("uv", {}).get("conflicts", [])
    for group in conflicts:
        for item in group:
            extra_name = item.get("extra") if isinstance(item, dict) else None
            if not (extra_name and extra_name not in extras):
                continue
            findings.append(route.Finding("major", pyproject, None, "robots/packaging", f"[tool.uv] conflicts references unknown extra {extra_name!r}"))

    includes = set(data.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find", {}).get("include", []))
    for required in ("harnessvla*", "environments", "environments.*"):
        if required in includes:
            continue
        findings.append(route.Finding("major", pyproject, None, "robots/packaging", f"[tool.setuptools.packages.find] include is missing {required!r}"))
    return findings


def check_e2e_syntax(rel: str, root: Path | None = None) -> list[route.Finding]:
    base = root or route.REPO_ROOT
    result = subprocess.run(["bash", "-n", rel], cwd=base, capture_output=True, text=True)
    if result.returncode == 0:
        return []
    return [route.Finding("critical", rel, None, "robots/e2e-syntax", result.stderr.strip())]


def check_e2e_targets(root: Path | None = None) -> list[route.Finding]:
    """核对 GPU 工作流与测试脚本支持的目标。"""
    base = root or route.REPO_ROOT
    runner_path = base / gpu_runner
    workflow_path = base / gpu_workflow
    if not (runner_path.is_file() and workflow_path.is_file()):
        return []

    runner_text = runner_path.read_text(encoding="utf-8")
    case_block = runner_text.split('case "$target" in', 1)
    runner_targets = set(re.findall(r"^\s{2}([a-z0-9][a-z0-9_-]*)\)\s*$", case_block[1], re.MULTILINE)) if len(case_block) == 2 else set()

    workflow_text = workflow_path.read_text(encoding="utf-8")
    comment_targets = set(re.findall(r'"/ci-([a-z0-9][a-z0-9_-]*)"', workflow_text))

    options_match = re.search(r"options:\s*\n((?:\s+-\s+[a-z0-9][a-z0-9_-]*\s*\n)+)", workflow_text)
    dispatch_targets = set(re.findall(r"-\s+([a-z0-9][a-z0-9_-]*)", options_match.group(1))) if options_match else set()

    findings: list[route.Finding] = []
    if dispatch_targets and dispatch_targets != runner_targets:
        findings.append(
            route.Finding(
                "major",
                gpu_workflow,
                None,
                "robots/e2e-targets",
                f"workflow_dispatch options {sorted(dispatch_targets)} differ from {gpu_runner} targets {sorted(runner_targets)}",
            )
        )
    if comment_targets and comment_targets != runner_targets:
        findings.append(
            route.Finding(
                "major",
                gpu_workflow,
                None,
                "robots/e2e-targets",
                f"/ci-* comment targets {sorted(comment_targets)} differ from {gpu_runner} targets {sorted(runner_targets)}",
            )
        )
    return findings


def main(argv: list[str] | None = None) -> int:
    command_line_options = route.check_parser(__doc__.splitlines()[0]).parse_args(argv)
    selection = route.select("robots", command_line_options)
    findings: list[route.Finding] = []

    touched_robots: set[str] = set()
    for change in selection.changes:
        if change.status == "D":
            continue
        match = re.match(r"^(environments/(?:simulation|real_world)/[a-zA-Z0-9_]+)/", change.path)
        if match and not match.group(1).endswith("/__pycache__"):
            touched_robots.add(match.group(1))
        if change.path.startswith("tests/e2e_tests/") and change.path.endswith(".sh"):
            findings += check_e2e_syntax(change.path)

    if selection.all_lines:
        for category in ("simulation", "real_world"):
            root = route.REPO_ROOT / "environments" / category
            touched_robots.update(path.parent.relative_to(route.REPO_ROOT).as_posix() for path in root.glob("*/__init__.py"))

    for robot_dir in sorted(touched_robots):
        findings += check_exports(robot_dir)
        for entry in (f"{robot_dir}/__init__.py", f"{robot_dir}/robot_spec.py", f"{robot_dir}/register_robot_environment.py"):
            if not (route.REPO_ROOT / entry).is_file():
                continue
            entry_findings = check_lazy_imports(entry)
            findings += entry_findings if selection.all_lines else selection.relevant(entry_findings)

    changed_paths = {c.path for c in selection.changes}
    if selection.all_lines or pyproject in changed_paths:
        findings += check_packaging()
    if selection.all_lines or {gpu_runner, gpu_workflow} & changed_paths:
        findings += check_e2e_targets()

    return route.report("robots", findings)


if __name__ == "__main__":
    raise SystemExit(main())
