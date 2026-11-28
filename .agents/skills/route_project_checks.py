#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 根据本次改动路径选择适用技能，并汇总各类检查结果。
"""将修改文件分配给对应的区域技能。"""

from __future__ import annotations
import argparse
import functools
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

skills_dir = Path(__file__).resolve().parent
harnessvla_remote = re.compile(r"github\.com[:/]RLinf/RPent(?:\.git)?\s+\(fetch\)")
severities = ("critical", "major", "minor")
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def toplevel() -> Path:
    found = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if found.returncode:
        raise SystemExit(f"error: run this inside an HarnessVLA checkout ({found.stderr.strip()})")
    return Path(found.stdout.strip())


REPO_ROOT = toplevel()


def shown(path: Path) -> str:
    """返回代理可读取的技能路径。"""
    return path.relative_to(skills_dir.parents[1]).as_posix()


def git(*args: str) -> str:
    """在仓库中执行 git 并返回标准输出。"""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def glob_regex(pattern: str) -> re.Pattern[str]:
    """编译路径匹配规则，区分单层和递归通配符。"""
    parts, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(parts) + r"\Z")


@dataclass(frozen=True)
class Area:
    """描述技能名称、负责路径和检查脚本。"""

    name: str
    patterns: tuple[str, ...]

    @property
    def skill(self) -> Path:
        return skills_dir / self.name / "SKILL.md"

    @property
    def check(self) -> Path:
        return skills_dir / self.name / f"check_{self.name}_changes.py"

    def owns(self, path: str) -> bool:
        return any(glob_regex(pattern).match(path) for pattern in self.patterns)


def read_paths(skill: Path) -> tuple[str, ...]:
    """读取 SKILL.md 元数据中的 paths 列表。"""
    lines = skill.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "---":
        return ()
    patterns: list[str] = []
    in_paths = False
    for line in lines[1:]:
        if line == "---":
            break
        if line.startswith("paths:"):
            in_paths = True
        elif in_paths and line.lstrip().startswith("- "):
            patterns.append(line.lstrip()[2:].strip().strip("\"'"))
        elif in_paths and line.strip():
            in_paths = False
    return tuple(patterns)


def load_areas() -> list[Area]:
    """加载声明负责路径和检查脚本的区域技能。"""
    areas = []
    for skill in sorted(skills_dir.glob("*/SKILL.md")):
        patterns = read_paths(skill)
        if not patterns:
            continue
        area = Area(skill.parent.name, patterns)
        if not area.check.is_file():
            raise SystemExit(f"error: {shown(area.skill)} declares paths: but {shown(area.check)} does not exist")
        areas.append(area)
    return areas


def ref_timestamp(ref: str) -> int | None:
    found = subprocess.run(["git", "log", "-1", "--format=%ct", ref, "--"], cwd=REPO_ROOT, capture_output=True, text=True)
    if found.returncode == 0 and found.stdout.strip():
        return int(found.stdout.strip())
    return None


def default_base() -> str:
    """选择 HarnessVLA 远程仓库的主分支作为比较基准。"""
    remotes = {line.split()[0] for line in git("remote", "-v").splitlines() if harnessvla_remote.search(line)}
    candidates = []
    for remote in remotes:
        ref = f"{remote}/main"
        timestamp = ref_timestamp(ref)
        if timestamp is not None:
            candidates.append((timestamp, ref))
    if candidates:
        return max(candidates)[1]
    for fallback in ("origin/main", "main"):
        if ref_timestamp(fallback) is not None:
            return fallback
    return "origin/main"


def merge_base(base: str) -> str:
    return git("merge-base", base, "HEAD").strip()


@dataclass(frozen=True)
class Change:
    """记录文件状态、路径和重命名前的路径。"""

    status: str
    path: str
    old_path: str | None = None


def changes(base: str) -> list[Change]:
    """列出工作区相对合并基准的修改文件。"""
    found: dict[str, Change] = {}
    for line in git("diff", "--name-status", "-M", merge_base(base)).splitlines():
        status, *paths = line.split("\t")
        old_path = paths[0] if len(paths) > 1 else None
        found[paths[-1]] = Change(status[0], paths[-1], old_path)
    for path in git("ls-files", "--others", "--exclude-standard").splitlines():
        found[path] = Change("A", path)
    return sorted(found.values(), key=lambda c: c.path)


def area_changes(name: str, base: str) -> list[Change]:
    """筛选指定区域负责的修改文件。"""
    area = next((a for a in load_areas() if a.name == name), None)
    if area is None:
        raise SystemExit(f"error: no area skill called {name!r} declares paths:")
    return [c for c in changes(base) if area.owns(c.path)]


@dataclass(frozen=True)
class Finding:
    """按统一格式记录检查发现的问题。"""

    severity: str
    path: str
    line: int | None
    rule: str
    message: str

    def __post_init__(self) -> None:
        if self.severity not in severities:
            raise ValueError(f"severity must be one of {severities}, got {self.severity!r}")

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{self.severity} {where} {self.rule}: {self.message}"


def report(area: str, findings: list[Finding]) -> int:
    """按严重程度输出问题，并返回检查状态。"""
    findings = sorted(set(findings), key=lambda f: (severities.index(f.severity), f.path, f.line or 0, f.rule))
    for finding in findings:
        print(finding)
    counts = {s: sum(f.severity == s for f in findings) for s in severities}
    summary = ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    print(f"{area}: {summary or 'no findings'}")
    return 1 if counts["critical"] or counts["major"] else 0


@functools.cache
def _added_lines_for(root: Path, base: str, path: str, old_path: str | None = None) -> frozenset[int]:
    """列出文件相对合并基准新增的行号。"""
    if old_path:
        diff = git("diff", "-U0", "-M", merge_base(base), "--", old_path, path)
    else:
        diff = git("diff", "-U0", merge_base(base), "--", path)
    lines: set[int] = set()
    for hunk in HUNK.finditer(diff):
        start = int(hunk[1])
        count = int(hunk[2]) if hunk[2] is not None else 1
        lines.update(range(start, start + count))
    return frozenset(lines)


def added_lines(base: str, path: str, old_path: str | None = None) -> frozenset[int]:
    """列出文件相对合并基准新增的行号。"""
    return _added_lines_for(REPO_ROOT, base, path, old_path)


@dataclass(frozen=True)
class Selection:
    """定义检查基准、文件范围和有效行范围。"""

    base: str
    changes: tuple[Change, ...]
    all_lines: bool

    def lines(self, change: Change) -> frozenset[int] | None:
        """返回需要检查的行号，None 表示全部行。"""
        if self.all_lines or change.status == "A":
            return None
        return added_lines(self.base, change.path, change.old_path)

    def relevant(self, findings: list[Finding]) -> list[Finding]:
        """保留无行号或位于检查范围内的问题。"""
        by_path = {c.path: c for c in self.changes}
        kept = []
        for finding in findings:
            if not finding.line or self.all_lines:
                kept.append(finding)
                continue
            change = by_path.get(finding.path)
            if change is None:
                continue
            lines = self.lines(change)
            if lines is None or finding.line in lines:
                kept.append(finding)
        return kept


def check_parser(description: str) -> argparse.ArgumentParser:
    """创建区域检查共用的命令行解析器。"""
    argument_parser = argparse.ArgumentParser(description=description)
    argument_parser.add_argument("--base", help="compare against this ref (default: HarnessVLA main)")
    argument_parser.add_argument("--all-lines", action="store_true", help="report findings on every line of the files, not only on new lines")
    argument_parser.add_argument("files", nargs="*", help="files to check (default: changed)")
    return argument_parser


def select(area: str, args: argparse.Namespace) -> Selection:
    """选择指定文件，未指定时检查区域内的修改文件。"""
    base = args.base or default_base()
    if not args.files:
        return Selection(base, tuple(area_changes(area, base)), args.all_lines)
    by_path = {c.path: c for c in changes(base)}
    paths = [Path(file).resolve().relative_to(REPO_ROOT).as_posix() for file in args.files]
    selected = tuple(by_path.get(path, Change("M", path)) for path in paths)
    return Selection(base, selected, args.all_lines)


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("command", choices=("list", "check"))
    argument_parser.add_argument("--base", help="compare against this ref (default: HarnessVLA main)")
    command_line_options = argument_parser.parse_args(argv)
    base = command_line_options.base or default_base()

    areas = load_areas()
    touched = changes(base)
    print(f"Base: {base} (merge base {merge_base(base)[:9]})\n")
    routed = {a.name: [c for c in touched if a.owns(c.path)] for a in areas}
    unrouted = [c for c in touched if not any(a.owns(c.path) for a in areas)]

    if command_line_options.command == "list":
        for area in areas:
            if routed[area.name]:
                print(f"{area.name}: read {shown(area.skill)}")
                for change in routed[area.name]:
                    print(f"  {change.status} {change.path}")
        if unrouted:
            print("unrouted (no area owns these):")
            for change in unrouted:
                print(f"  {change.status} {change.path}")
        if not touched:
            print("No changes against the base.")
        return 0

    failed = []
    for area in areas:
        files = [c.path for c in routed[area.name]]
        if not files:
            continue
        print(f"== {area.name} ({len(files)} file(s))", flush=True)
        result = subprocess.run([sys.executable, str(area.check), "--base", base, *files], cwd=REPO_ROOT)
        if result.returncode:
            failed.append(area.name)
        print(flush=True)
    if unrouted:
        print("unrouted (no area check covers these):")
        for change in unrouted:
            print(f"  {change.status} {change.path}")
    if failed:
        print(f"Checks with critical or major findings: {', '.join(failed)}")
        return 1
    print("No critical or major findings." if touched else "No changes against the base.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
