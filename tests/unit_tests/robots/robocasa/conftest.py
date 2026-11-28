# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 make_corpus、make_native_corpus 等夹具。

Small, offline RoboCasa memory corpora for contract tests."""

from __future__ import annotations
import json
import pytest


@pytest.fixture
def make_corpus():
    def create(root, *, tasks=("OpenDrawer", "StirVegetables"), markdown=None, global_memory=True):
        from environments.simulation.robocasa.task_memory.prepare_task_memory import GLOBAL_FILE, task_files

        files = {}
        markdown = tasks if markdown is None else markdown
        for task in tasks:
            names = task_files(task)
            files[names[0]] = json.dumps({"task": task, "seed": 0, "success": True}) + "\n"
            files[names[1]] = '{"action":"vla_act"}\n'
            if task in markdown:
                files[names[2]] = f"# {task}\nRe-ground from live observations.\n"
        if global_memory:
            files[GLOBAL_FILE] = "# Reviewed global prior\nPreserve productive contact.\n"
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        root.mkdir(parents=True, exist_ok=True)
        return root

    return create


@pytest.fixture
def make_native_corpus(tmp_path):
    """使用明确的合成探索证据测试真实记忆合并接口。"""

    def create(root, *, task="OpenDrawer", split="target"):
        from harnessvla.memory import MemoryManager

        tag = f"{task}_{split}_s0"
        run = tmp_path / f"synthetic-export-{tag}"
        run.mkdir(exist_ok=True)
        (run / f"{tag}.json").write_text('{"fixture": "synthetic export"}\n')
        (run / f"{tag}_recipe.jsonl").write_text('{"action":"move_to","fixture":true}\n')
        memory_inbox = root / "_internal/inbox" / tag
        memory_inbox.mkdir(parents=True)
        common = f"evidence:\n  cells: [{tag}]\nconfidence: single-shot\n"
        (memory_inbox / "family.md").write_text(
            f"---\nscope: task-family\nsuite: robocasa\nregime: {split}\n"
            f"task_id: {task}\ntask_language: Synthetic offline test task\n" + common + "---\nSynthetic task-family note; no robot was run.\n"
        )
        (memory_inbox / "global.md").write_text(
            "---\nscope: global\nkind: strategy\ntitle: Synthetic test prior\n"
            "applies_when: Offline test only\n" + common + "---\nSynthetic global note; no robot was run.\n"
        )
        result = MemoryManager(root).merge_memory(cell_tag=tag, run_state_dir=run, solved=True)
        assert result["task"] == result["task-family"] == result["global"] == 1
        assert not result["skipped"]
        return root

    return create
