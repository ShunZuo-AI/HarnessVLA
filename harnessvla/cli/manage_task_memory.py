# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""harnessvla-memory 命令入口，提供本地经验库校验、整理和合并操作。"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from harnessvla.memory import MemoryManager
from harnessvla.utils.project_paths_and_devices import get_memory_dir


def build_memory_parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(prog="harnessvla-memory")
    argument_parser.add_argument("--memory-dir", type=Path, default=get_memory_dir("libero"), help="Local corpus root (default: memory/libero).")
    subparsers = argument_parser.add_subparsers(dest="command", required=True)

    merge = subparsers.add_parser("merge", help="Publish one completed cell.")
    merge.add_argument("--cell", required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    merge.add_argument("--solved", action="store_true", help="Mark the cell as solved so its task audit and recipe are published.")
    subparsers.add_parser("validate", help="Validate published memory leaves.")
    subparsers.add_parser("build-index", help="Rebuild MEMORY.md.")
    return argument_parser


def merge_command(options: argparse.Namespace, memory: MemoryManager) -> int:
    """发布任务记忆并输出 JSON 摘要。"""
    summary = memory.merge_memory(cell_tag=options.cell, run_state_dir=options.output_dir, solved=options.solved)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def validate_command(options: argparse.Namespace, memory: MemoryManager) -> int:
    """输出记忆校验结果，存在问题时返回非零状态。"""
    problems = memory.validate()
    print("\n".join(problems) if problems else "local memory is valid")
    return int(bool(problems))


def build_index_command(options: argparse.Namespace, memory: MemoryManager) -> int:
    """重建记忆索引并输出文件路径。"""
    index_path = memory.rebuild_index()
    print(index_path if index_path is not None else "no indexable memory leaves; MEMORY.md not regenerated")
    return 0


memory_commands = {"merge": merge_command, "validate": validate_command, "build-index": build_index_command}


def main() -> int:
    """解析记忆命令并交给对应处理器。"""
    options = build_memory_parser().parse_args()
    memory = MemoryManager(options.memory_dir)
    return memory_commands[options.command](options, memory)


if __name__ == "__main__":
    raise SystemExit(main())
