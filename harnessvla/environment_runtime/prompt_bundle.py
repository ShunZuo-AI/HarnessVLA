# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义机器人提供给规划器的系统提示词、用户提示词及变量容器。"""

from __future__ import annotations
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from harnessvla.planner_prompts.format_prompt_sections import PromptNode, format_prompt

PromptFactory = Callable[..., PromptNode]


@dataclass(frozen=True)
class PromptBundle:
    """保存机器人提供的提示词工厂。"""

    system: PromptFactory
    user: PromptFactory

    def render(self, variant: str, *, variables: Mapping[str, object] | None = None) -> str:
        """渲染系统或用户提示词。"""
        prompt_template = getattr(self, variant)(variables)
        return format_prompt(prompt_template, variables=variables)
