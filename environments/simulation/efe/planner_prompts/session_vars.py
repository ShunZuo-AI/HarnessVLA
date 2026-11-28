# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""生成 EFE/Harbor 共用的运行标识和提示词变量。"""

from __future__ import annotations
import hashlib
from pathlib import Path


def recipe_tag(task_name: str, instruction: str) -> str:
    """返回用于运行目录和记忆的稳定任务标识。"""
    instruction_hash = hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:8]
    return f"{task_name}_{instruction_hash}"


def prompt_vars(*, workdir: Path, output_dir: Path, memory_dir: Path, skills: bool) -> dict[str, object]:
    """返回 EFE 提示词使用的变量。"""
    return {"workdir": str(workdir), "output_dir": str(output_dir), "memory_dir": str(memory_dir), "skills": skills}
