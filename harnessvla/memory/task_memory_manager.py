# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""维护跨运行经验库，索引、读取、校验、合并经验及访问权限。"""

from __future__ import annotations
import fcntl
import os
import re
import shutil
from pathlib import Path
from typing import Any
import yaml
from harnessvla.utils.project_paths_and_devices import get_repo_root
from harnessvla.utils.run_logging import get_logger

logger = get_logger("memory")

scopes = {"global", "task-family"}
KINDS = {"primitive", "perception", "strategy", "failure", "infra"}
CONFIDENCE = {"single-shot", "probable", "verified"}
prefixes = ("new_global_", "new_task-family_", "new_", "task-family_")
_KINDS = tuple(f"{kind}_" for kind in sorted(KINDS))


def split_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(errors="replace")
    if not text.startswith("---"):
        raise ValueError("missing YAML frontmatter")
    end = text.find("\n---", 3)
    if end < 0:
        raise ValueError("unterminated YAML frontmatter")
    try:
        metadata = yaml.safe_load(text[3:end])
    except yaml.YAMLError as exception:
        raise ValueError(f"invalid YAML frontmatter: {exception}") from exception
    if not isinstance(metadata, dict):
        raise ValueError("frontmatter must be a mapping")
    return metadata, text[end + 4 :]


def _validate(metadata: dict[str, Any]) -> None:
    scope = metadata.get("scope")
    if scope not in scopes:
        raise ValueError(f"scope must be one of {sorted(scopes)}, got {scope!r}")
    if scope == "task-family":
        for field in ("suite", "regime", "task_id", "task_language"):
            if metadata.get(field) in (None, ""):
                raise ValueError(f"task-family memory requires {field!r}")
    else:
        if metadata.get("kind") not in KINDS:
            raise ValueError(f"kind must be one of {sorted(KINDS)}")
        for field in ("title", "applies_when"):
            if not str(metadata.get(field, "")).strip():
                raise ValueError(f"global memory requires {field!r}")
    if metadata.get("confidence") not in CONFIDENCE:
        raise ValueError(f"confidence must be one of {sorted(CONFIDENCE)}")
    evidence = metadata.get("evidence") or {}
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be a mapping")
    if not isinstance(evidence.get("cells"), list) or not evidence["cells"]:
        raise ValueError("evidence.cells must be a non-empty list")


def canonical_id(path: Path, metadata: dict[str, Any]) -> str:
    if metadata["scope"] == "task-family":
        return f"task-family_{metadata['suite']}_{metadata['regime']}_t{metadata['task_id']}"
    stem = re.sub(r"_draft$", "", path.stem)
    for prefix in (*prefixes, *_KINDS):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    return str(metadata.get("id") or stem).strip()


def _render(metadata: dict[str, Any], body: str) -> str:
    return "---\n" + yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True) + "---\n" + body


def merge_evidence(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    old_evidence = old.get("evidence") or {}
    new_evidence = new.get("evidence") or {}
    cells = sorted({*old_evidence.get("cells", []), *new_evidence.get("cells", [])})
    evidence = {**old_evidence, "cells": cells, "attempts": int(old_evidence.get("attempts") or 0) + int(new_evidence.get("attempts") or 0)}
    for key in ("solved_seeds", "failed_seeds", "contradicted_by"):
        if key in old_evidence or key in new_evidence:
            evidence[key] = sorted({*old_evidence.get(key, []), *new_evidence.get(key, [])})
    tasks = {str(cell).rsplit("_s", 1)[0] for cell in cells}
    confidence = "verified" if len(cells) >= 3 and len(tasks) >= 2 else "probable" if len(cells) >= 2 else "single-shot"
    return {**old, "evidence": evidence, "confidence": confidence}


def _has_local_memory(root: Path) -> bool:
    return root.is_dir() and any(path.is_file() for path in root.rglob("*"))


class MemoryManager:
    """管理单个记忆库的合并、校验和同步。"""

    def __init__(self, root: str | Path, *, memory_access: str = "read_only", inbox_cell_tag: str | None = None) -> None:
        self._root = Path(root).resolve()
        self._memory_access = memory_access
        self._inbox_cell_tag = inbox_cell_tag

    @property
    def root(self) -> Path:
        """返回已解析的记忆库根目录。"""
        return self._root

    def check_layout(self) -> None:
        """拒绝未迁移的旧记忆布局，避免静默漏读。"""
        for old, current in (("task_only", "task-specific"), ("suite", "task-family")):
            if (self._root / old).exists() and not (self._root / current).is_dir():
                raise ValueError(f"legacy memory directory {self._root / old}: download the updated corpus with {current}/ into a fresh directory")

    file_tool_description = ""

    def authorize_read(self, path: str | Path) -> Path:
        """解析路径并检查当前运行的记忆读取权限。"""
        return self._authorize(path, write=False)

    def list_directory(self, path: str | Path) -> tuple[Path, list[str] | None]:
        """检查目录访问权限并返回可见条目。"""
        resolved = self._authorize(path, write=False)
        return resolved, sorted(os.listdir(resolved)) if resolved.exists() else None

    def record_read(self, path: Path, content: str) -> None:
        """按审计要求记录文件工具实际返回的内容。"""

    def authorize_write(self, path: str | Path) -> Path:
        """解析路径并检查当前运行的记忆写入权限。"""
        return self._authorize(path, write=True)

    def _authorize(self, path: str | Path, *, write: bool) -> Path:
        repo_root = get_repo_root()
        resolved = (repo_root / path).resolve()
        if not resolved.is_relative_to(self._root):
            if resolved.is_relative_to((repo_root / "memory").resolve()):
                raise PermissionError(f"access to another robot's memory is denied: {path}")
            return resolved

        parts = resolved.relative_to(self._root).parts
        if self._memory_access == "inbox_write" and parts[:3] == ("_internal", "inbox", self._inbox_cell_tag):
            return resolved
        if write:
            raise PermissionError(f"writing to memory is denied in this mode: {path}")
        # Keep published results and root-level Markdown readable, including
        # hand-maintained notes without frontmatter.
        if not parts or parts[0] in {"global", "task-family", "task-specific", "results"} or (len(parts) == 1 and parts[0].endswith(".md")):
            return resolved
        raise PermissionError(f"reading this memory path is denied: {path}")

    def merge_memory(self, *, cell_tag: str, run_state_dir: str | Path, solved: bool) -> dict[str, Any]:
        """加锁发布记忆草稿、成功产物并重建索引。"""
        self.check_layout()
        run_directory = Path(run_state_dir).resolve()
        self.prepare_merge_directories()
        summary: dict[str, Any] = {"cell": cell_tag, "global": 0, "task-family": 0, "task": 0, "evidence": 0, "conflicts": 0, "skipped": []}
        lock_path = self._root / "_internal" / "merge.lock"
        lock_path.touch(exist_ok=True)
        with lock_path.open("r+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            self.publish_memory_drafts(cell_tag, summary)
            self.publish_task_artifacts(cell_tag, run_directory, solved, summary)
            self.rebuild_index()
        return summary

    def prepare_merge_directories(self) -> None:
        """创建发布目录、冲突目录和草稿归档目录。"""
        for directory in ("global", "task-family", "task-specific", "_internal/conflicts", "_internal/merged", "_internal/inbox"):
            (self._root / directory).mkdir(parents=True, exist_ok=True)

    def publish_memory_drafts(self, cell_tag: str, summary: dict[str, Any]) -> None:
        """依次发布有效草稿，并归档本次已处理的收件目录。"""
        inbox = self._root / "_internal" / "inbox" / cell_tag
        published = False
        for draft_path in sorted(inbox.glob("*.md")):
            published = self.publish_memory_draft(draft_path, cell_tag, summary) or published
        if not published:
            return
        archive_path = self._root / "_internal" / "merged" / cell_tag
        if archive_path.exists():
            shutil.rmtree(archive_path)
        shutil.move(str(inbox), str(archive_path))

    def publish_memory_draft(self, draft_path: Path, cell_tag: str, summary: dict[str, Any]) -> bool:
        """校验并发布单份草稿，无效草稿保留在收件目录。"""
        try:
            metadata, body = split_frontmatter(draft_path)
            _validate(metadata)
        except ValueError as exception:
            summary["skipped"].append(f"{draft_path.name}: {exception}")
            return False
        memory_id = canonical_id(draft_path, metadata)
        metadata["id"] = memory_id
        destination = self._root / metadata["scope"] / f"{memory_id}.md"
        if destination.exists():
            self.merge_existing_draft(draft_path, destination, cell_tag, metadata, body, summary)
        else:
            destination.write_text(_render(metadata, body))
            summary[metadata["scope"]] += 1
        return True

    def merge_existing_draft(self, draft_path: Path, destination: Path, cell_tag: str, metadata: dict[str, Any], body: str, summary: dict[str, Any]) -> None:
        """合并未计入的证据，正文冲突时保留原文并归档草稿。"""
        try:
            existing_metadata, existing_body = split_frontmatter(destination)
        except ValueError:
            self.archive_memory_conflict(cell_tag, metadata, body, summary)
            summary["skipped"].append(f"{draft_path.name}: existing non-mergeable note {destination.name} left untouched")
            return
        credited_cells = (existing_metadata.get("evidence") or {}).get("cells") or []
        if cell_tag in credited_cells:
            return
        merged_metadata = merge_evidence(existing_metadata, metadata)
        destination.write_text(_render(merged_metadata, existing_body))
        summary["evidence"] += 1
        if body.strip() != existing_body.strip():
            self.archive_memory_conflict(cell_tag, metadata, body, summary)

    def archive_memory_conflict(self, cell_tag: str, metadata: dict[str, Any], body: str, summary: dict[str, Any]) -> None:
        """保存冲突草稿并累计冲突数。"""
        conflict_path = self._root / "_internal" / "conflicts" / f"{metadata['id']}__from_{cell_tag}.md"
        conflict_path.write_text(_render(metadata, body))
        summary["conflicts"] += 1

    def publish_task_artifacts(self, cell_tag: str, run_directory: Path, solved: bool, summary: dict[str, Any]) -> None:
        """仅为成功任务发布完整的审计与回放文件对。"""
        audit_path = run_directory / f"{cell_tag}.json"
        recipe_path = run_directory / f"{cell_tag}_recipe.jsonl"
        if not solved or not audit_path.exists() or not recipe_path.exists():
            return
        audit_target = self._root / "task-specific" / audit_path.name
        recipe_target = self._root / "task-specific" / recipe_path.name
        if audit_target.exists() != recipe_target.exists():
            summary["skipped"].append("incomplete existing task audit/recipe pair")
            return
        if audit_target.exists():
            return
        shutil.copy2(audit_path, audit_target)
        shutil.copy2(recipe_path, recipe_target)
        summary["task"] = 1

    def rebuild_index(self) -> Path | None:
        """根据全局与任务族记忆重建索引，跳过无效元数据。"""
        self.check_layout()
        root = self._root
        groups: dict[str, list[tuple[str, dict[str, Any]]]] = {"global": [], "task-family": []}
        for scope in groups:
            for path in sorted((root / scope).glob("*.md")):
                text = path.read_text(errors="replace")
                if not text.startswith("---"):
                    continue
                try:
                    metadata, _ = split_frontmatter(path)
                except ValueError:
                    continue
                groups[scope].append((path.name, metadata))
        index = root / "MEMORY.md"
        if not any(groups.values()):
            return None
        lines = ["# Layered memory index", "", "Generated from memory leaf frontmatter."]
        for scope, title in (("global", "Global"), ("task-family", "Task-family")):
            lines.extend(("", f"## {title}", ""))
            if not groups[scope]:
                lines.append("_(none)_")
                continue
            for filename, metadata in groups[scope]:
                label = metadata.get("title") or metadata.get("id") or filename
                applies = metadata.get("applies_when") or ""
                suffix = f" — {applies}" if applies else ""
                lines.append(f"- [{label}]({scope}/{filename}){suffix}")
        index = root / "MEMORY.md"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text("\n".join(lines) + "\n")
        return index

    def validate(self) -> list[str]:
        """校验带元数据的记忆条目，普通 Markdown 无需校验。"""
        try:
            self.check_layout()
        except ValueError as exception:
            return [str(exception)]
        root = self._root
        problems: list[str] = []
        ids: dict[str, Path] = {}
        for scope in ("global", "task-family"):
            for path in sorted((root / scope).glob("*.md")):
                text = path.read_text(errors="replace")
                if not text.startswith("---"):
                    continue
                try:
                    metadata, _ = split_frontmatter(path)
                    _validate(metadata)
                except ValueError as exception:
                    problems.append(f"{path.relative_to(root)}: {exception}")
                    continue
                memory_id = str(metadata.get("id") or "")
                if memory_id != path.stem:
                    problems.append(f"{path.relative_to(root)}: id {memory_id!r} does not match filename")
                if memory_id in ids:
                    problems.append(f"{path.relative_to(root)}: duplicate id also in {ids[memory_id].relative_to(root)}")
                ids[memory_id] = path
        return problems

    def sync(self, *, remote_repo: str, allow_patterns: tuple[str, ...] | None = None) -> Path:
        """从 Hugging Face 数据集同步记忆库。"""
        robot_name = self._root.name
        repo_id = os.environ.get("HARNESSVLA_MEMORY_HF_REPO", remote_repo)

        if os.environ.get("HF_HUB_OFFLINE") == "1":
            if not _has_local_memory(self._root):
                logger.warning("HF_HUB_OFFLINE=1 but no local memory was found under %s", self._root)
            return self._root

        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=repo_id, repo_type="dataset", local_dir=str(self._root.parent), allow_patterns=list(allow_patterns or (f"{robot_name}/**",))
            )
        except Exception as exception:
            if _has_local_memory(self._root):
                logger.warning("could not sync '%s' from '%s': %s; continuing with local memory under %s", robot_name, repo_id, exception, self._root)
            else:
                logger.warning("could not sync '%s' from '%s': %s; no local memory was found under %s", robot_name, repo_id, exception, self._root)

        return self._root


__all__ = ["MemoryManager"]
