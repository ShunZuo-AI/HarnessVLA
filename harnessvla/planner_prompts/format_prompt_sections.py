# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将嵌套的提示词片段、列表和变量渲染成最终文本。"""

from __future__ import annotations
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from harnessvla.utils.substitute_template_variables import substitute_text


@dataclass(frozen=True)
class BulletList:
    """将条目渲染为 Markdown 无序列表。"""

    items: tuple[Any, ...]

    def __init__(self, items: Sequence[Any]):
        """将提示词节点组成无序列表。"""
        object.__setattr__(self, "items", tuple(items))


@dataclass(frozen=True)
class Numbered:
    """将条目渲染为 Markdown 有序列表。"""

    items: tuple[Any, ...]

    def __init__(self, items: Sequence[Any]):
        """将提示词节点组成有序列表。"""
        object.__setattr__(self, "items", tuple(items))


PromptNode = str | Mapping[str, Any] | Sequence[Any] | BulletList | Numbered


def format_prompt(prompt: PromptNode, *, variables: Mapping[str, object] | None = None) -> str:
    """将 Python 提示词结构渲染为文本。"""
    prompt_variables = {k: str(v) for k, v in (variables or {}).items()}
    return render_node(prompt, prompt_variables, depth=0).strip() + "\n"


def render_node(value: Any, variables: Mapping[str, str], *, depth: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return substitute_text(clean_text(value), variables, strict=True)
    if isinstance(value, BulletList):
        return render_list(value.items, variables, depth=depth, ordered=False)
    if isinstance(value, Numbered):
        return render_list(value.items, variables, depth=depth, ordered=True)
    if isinstance(value, Mapping):
        return render_mapping(value, variables, depth=depth)
    if isinstance(value, Sequence):
        return render_list(value, variables, depth=depth, ordered=False)
    return str(value)


def render_mapping(value: Mapping[str, Any], variables: Mapping[str, str], *, depth: int) -> str:
    """将映射项渲染为带标题的提示词段落。"""
    parts: list[str] = []
    for title, body in value.items():
        rendered = render_node(body, variables, depth=depth + 1).strip()
        if not rendered:
            continue
        if depth == 0:
            section = ["═" * 71, title, "═" * 71, "", rendered]
            parts.append("\n".join(section))
        else:
            parts.append(f"{'#' * min(depth + 2, 6)} {title}\n\n{rendered}")
    return "\n\n\n".join(parts)


def render_list(items: Sequence[Any], variables: Mapping[str, str], *, depth: int, ordered: bool) -> str:
    """将提示词节点渲染为 Markdown 列表。"""
    rendered_items = [render_node(item, variables, depth=depth + 1).strip() for item in items]
    rendered_items = [item for item in rendered_items if item]
    rendered_blocks: list[str] = []
    for index, item in enumerate(rendered_items, 1):
        marker = f"{index}." if ordered else "-"
        first_line, *continuation_lines = item.splitlines()
        continuation_indent = " " * (len(marker) + 1)
        indented_continuations = [continuation_indent + line for line in continuation_lines]
        rendered_blocks.append("\n".join([f"{marker} {first_line}", *indented_continuations]))
    separator = "\n\n" if ordered else "\n"
    return separator.join(rendered_blocks)


def clean_text(text: str) -> str:
    return textwrap.dedent(text).strip()
