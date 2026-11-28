# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""查找、列举和校验 RoboDojo 任务配置，并处理任务自然语言描述。"""

from __future__ import annotations
from pathlib import Path
import yaml


def task_config_dir(source_root: str | Path) -> Path:
    return Path(source_root).expanduser() / "task" / "RoboDojo" / "config"


def is_available(source_root: str | Path | None = None) -> bool:
    return source_root is not None and task_config_dir(source_root).is_dir()


def list_tasks(source_root: str | Path | None = None) -> list[str]:
    """列出 RoboDojo 任务配置名称。"""
    if source_root is None:
        return []
    cfg_dir = task_config_dir(source_root)
    if not cfg_dir.is_dir():
        return []
    return sorted(p.stem for p in cfg_dir.glob("*.yml") if p.stem != "_task")


def task_config_path(task_name: str, source_root: str | Path) -> Path:
    return task_config_dir(source_root) / f"{task_name}.yml"


def task_summary(task_name: str, source_root: str | Path | None = None) -> dict:
    """读取任务中各类物体的静态摘要。"""

    if source_root is None:
        return {"task": task_name}
    path = task_config_path(task_name, source_root)
    if not path.exists():
        return {"task": task_name, "error": f"config not found: {path}"}
    task_config = yaml.safe_load(path.read_text(errors="replace")) or {}
    summary: dict = {"task": task_name}
    for section in ("Rigid", "Articulation", "Geometry", "Cloth"):
        items = task_config.get(section) or []
        labels: list[str] = []
        for group in items:
            for category in group.get("category", []):
                labels.extend(category.get("label", []) or [category.get("name", "?")])
        if labels:
            summary[section.lower()] = sorted(set(labels))
    return summary


def validate_task(task_name: str, source_root: str | Path | None = None) -> str | None:
    """任务未知时返回错误文本，否则返回 None。"""
    if not is_available(source_root):
        return None  # workspace not configured here; defer validation
    if task_name not in list_tasks(source_root):
        return f"unknown RoboDojo task {task_name!r}; known tasks: " + ", ".join(list_tasks(source_root))
    return None


def validate_instruction(value: str) -> str:
    """在输入边界拒绝空指令和未替换的模板标记。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("RoboDojo instruction must be a nonempty string")
    if "<" in value or ">" in value:
        raise ValueError("RoboDojo instruction contains unresolved template markers")
    return value


def resolve_instruction(env) -> str:
    """从已初始化任务描述管理器读取环境零的指令。"""
    return validate_instruction(env.obs_manager.desc_manager.get_one_description()[0])
