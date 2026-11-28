#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 按 Read the Docs 的方式构建中英文文档。
"""在本地构建中英文文档。"""

from __future__ import annotations
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

required_docs_modules = ("sphinx", "pydata_sphinx_theme", "sphinx_copybutton", "sphinx_design", "sphinx_reredirects", "sphinx_sitemap")
# A warning record starts at "<path>[:<line>]: WARNING" or a bare "WARNING:".
record_start = re.compile(r"^(?:\S+: )?(?:WARNING|ERROR|SEVERE)[:\s]")


def repo_root() -> Path:
    try:
        run_result = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
        return Path(run_result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return Path.cwd()


def has_docs_stack(python: Path) -> bool:
    if not python.exists():
        return False
    probe = subprocess.run([str(python), "-c", "; ".join(f"import {mod}" for mod in required_docs_modules)], capture_output=True)
    return probe.returncode == 0


def ensure_venv(venv: Path, requirements: Path, *, explicit: bool = False) -> Path:
    """选择包含文档依赖的 Python，必要时创建环境。"""
    python = venv / "bin" / "python"
    if has_docs_stack(python):
        return python
    if not explicit:
        current = Path(sys.executable)
        if has_docs_stack(current):
            return current

    if not python.exists():
        print(f"[build_docs] creating {venv}")
        if shutil.which("uv"):
            subprocess.run(["uv", "venv", str(venv), "--python", "3.11"], check=True)
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)

    print(f"[build_docs] installing {requirements.name}")
    environment = {**os.environ, "UV_HTTP_TIMEOUT": "180"}
    if shutil.which("uv"):
        subprocess.run(["uv", "pip", "install", "--python", str(python), "-r", str(requirements)], check=True, env=environment)
    else:
        subprocess.run([str(python), "-m", "pip", "install", "-q", "-r", str(requirements)], check=True)
    return python


def split_records(stderr: str) -> list[str]:
    """按警告条目合并 Sphinx 标准错误输出。"""
    records: list[str] = []
    for line in stderr.splitlines():
        if record_start.match(line) or not records:
            records.append(line)
        else:
            records[-1] += "\n" + line
    return [record for record in records if record.strip()]


def build(python: Path, source: Path, output: Path) -> list[str]:
    """构建指定语言文档并返回警告。"""
    result = subprocess.run(
        [str(python), "-m", "sphinx", "-b", "html", "-E", "-N", "-W", "--keep-going", "-q", str(source), str(output)],
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C.UTF-8", "LANG": "C.UTF-8"},
    )
    records = [r for r in split_records(result.stderr) if record_start.match(r)]
    if result.returncode != 0 and not records:
        detail = (result.stderr.strip() or result.stdout.strip())[-2000:]
        records.append(f"sphinx-build exited {result.returncode}\n{detail}" if detail else f"sphinx-build exited {result.returncode}")
    return records


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--lang", choices=("en", "zh", "both"), default="both")
    argument_parser.add_argument(
        "--venv", type=Path, default=os.environ.get("DOCS_VENV"), help="virtualenv to build in (default: active Python if ready, else <repo>/.docs-venv)"
    )
    argument_parser.add_argument("--keep-output", action="store_true", help="keep the generated HTML")
    command_line_options = argument_parser.parse_args(argv)

    root = repo_root()
    explicit = command_line_options.venv is not None
    venv = command_line_options.venv or root / ".docs-venv"
    python = ensure_venv(venv, root / "docs" / "requirements.txt", explicit=explicit)

    languages = ("en", "zh") if command_line_options.lang == "both" else (command_line_options.lang,)
    destination = root / "docs" / "build" / "check" if command_line_options.keep_output else Path(tempfile.mkdtemp(prefix="harnessvla-docs-"))

    total = 0
    for language in languages:
        source = root / "docs" / f"source-{language}"
        print(f"[build_docs] building {source.name}")
        records = build(python, source, destination / language)
        total += len(records)
        for record in records:
            print(record)
        print(f"[build_docs] {source.name}: {len(records)} warning(s)")

    if not command_line_options.keep_output:
        shutil.rmtree(destination, ignore_errors=True)

    if total:
        print(f"\n{total} warning(s) — Read the Docs builds with fail_on_warning, so this fails the docs check.", file=sys.stderr)
        return 1
    print("\nBoth builds are clean." if len(languages) > 1 else "\nBuild is clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
