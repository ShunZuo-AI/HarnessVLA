# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""替换提示词中的 {{变量名}}，检查缺失变量。"""

from __future__ import annotations
import re
from collections.abc import Mapping
from typing import Any
from harnessvla.utils.run_logging import get_output_dir

# 匹配 {{变量名}}，允许变量名两侧留空格。
placeholder = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def default_variables() -> dict[str, str]:
    """返回所有模板可用的内置变量。"""
    return {"output_dir": str(get_output_dir())}


def substitute_text(text: str, variables: Mapping[str, Any], *, strict: bool = False) -> str:
    """替换文本中的模板变量，可严格检查缺失变量。"""

    def replace_placeholder(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in variables:
            return str(variables[name])
        if strict:
            raise KeyError(name)
        return match.group(0)

    return placeholder.sub(replace_placeholder, text)


def substitute(template: Any, variables: Mapping[str, Any] | None = None, *, strict: bool = False) -> Any:
    """递归替换嵌套数据中的模板变量。"""
    if variables is None:
        variables = default_variables()
    if isinstance(template, str):
        return substitute_text(template, variables, strict=strict)
    if isinstance(template, list):
        return [substitute(template_item, variables, strict=strict) for template_item in template]
    if isinstance(template, dict):
        return {key: substitute(value, variables, strict=strict) for key, value in template.items()}
    return template
