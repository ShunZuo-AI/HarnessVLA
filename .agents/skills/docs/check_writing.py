#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""按页面类型检查可自动识别的文档写作问题。"""

from __future__ import annotations
import ast
import json
import re
from pathlib import Path
import check_rst_markup
import route_project_checks as route

type_prefixes = (
    ("get_started/", "guide"),
    ("simulators/", "simulator"),
    ("real_world_robots/", "simulator"),
    ("real_world_demos/", "guide"),
    ("guides/", "guide"),
    ("toolkits/", "guide"),
    ("development/", "development"),
    ("leaderboard/", "reference"),
    ("resources/", "other"),
)
simulator_page = re.compile(r"docs/source-(en|zh)/rst_source/simulators/(?!index\.rst|_)[^/]+\.rst")
simulator_required = {
    "en": ("Overview", "Tasks", "Observation and Action", "Run a Task", "View Results"),
    "zh": ("概览", "task_definitions", "观测与动作", "运行一个任务", "查看结果"),
}
simulator_install = {"en": ("Installation", "Installation and Resources"), "zh": ("安装", "安装与资源准备")}

#: Severity of an internal code name, by page type; other types are not checked.
code_name_severity = {"simulator": "major", "guide": "major"}

LITERAL = re.compile(r"``([^`\n]+)``")
sphinx_api_role = re.compile(r":(?:py:)?(?:meth|func|class|mod|attr|obj|data|exc):`([^`\n]+)`")
role_target = re.compile(r"<([^>]+)>")
#: A name that reads as code rather than a word or product: CamelCase with an
#: inner capital, or snake_case, at least four characters long.
code_like = re.compile(r"^(?=.{4,})(?:[A-Za-z0-9]*[a-z][A-Z][A-Za-z0-9]*|[a-z0-9]+(?:_[a-z0-9]+)+)$")
file_name = re.compile(r"\.[A-Za-z]{1,12}$")
DEFINITION = re.compile(r"^\s*(?:class|def)\s+([A-Za-z_]\w*)", re.MULTILINE)
yaml_key = re.compile(r"^\s*([A-Za-z_]\w*)\s*:", re.MULTILINE)
underline = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
MARKUP = re.compile(r"``[^`]*``|:\w+:`[^`]*`|`[^`]*`_{0,2}|\*\*|\|")

#: User-facing tool and planner names that appear legitimately in user guides.
user_facing_names = frozenset({
    "claude_code",
    "gemini_cli",
    "move_to",
    "move_to_pose",
    "set_gripper",
    "get_image",
    "get_state",
    "back_project",
    "segment",
    "geometry",
    "wam_act",
    "efe_submit",
    "efe_reset",
    "HarnessVLAEfeAgent",
    "history_length",
    "skills",
    "finish",
    "terminated",
})

en_phrases = re.compile(
    r"\b(simply|easily|obviously|basically|seamless(?:ly)?|powerful|robust|"
    r"comprehensive|cutting-edge|state-of-the-art|leverag(?:e|es|ed|ing)|crucial|"
    r"pivotal|delve|showcases?|empowers?|it is worth noting|please note|note that|"
    r"in order to|allows you to|enables you to|a wide range of|currently|not just)\b",
    re.IGNORECASE,
)
HAN = r"\u4e00-\u9fff"
zh_patterns = (
    (re.compile("您"), "address the reader as 你, or omit the subject"),
    (re.compile("[「」]"), "use “” for quotes"),
    (re.compile("值得注意的是|需要注意的是"), "state the fact, or move it into a note or warning"),
    (re.compile("进行"), "use the verb directly: 进行训练 → 训练"),
    (re.compile("当[^，。；：！？]{1,30}时"), "drop 当……时 where ……后 or ……时 alone reads naturally"),
    (re.compile("(?:不是|并非)[^。！？\n]{1,40}而是"), "state directly what it is instead of framing it as 不是……而是……"),
    (re.compile(f"(?<=[{HAN}\u3001-\u301f\uff01-\uff5e])[,;:!?](?=\\s|$|[{HAN}])"), "use full-width punctuation in a Chinese sentence"),
    (re.compile(f"[{HAN}][A-Za-z0-9]|[A-Za-z0-9][{HAN}]"), "put a space between Chinese and English or digits"),
)


def page_type(rel: str) -> str | None:
    """根据文档所在目录确定页面类型。"""
    match = re.match(r"docs/source-(?:en|zh)/rst_source/(.+\.rst)$", rel)
    if not match:
        return None
    sub = match[1]
    name = sub.rsplit("/", 1)[-1]
    if name == "index.rst" or name.endswith("_index.rst"):
        return "index"
    if sub == "guides/cli.rst":
        return "reference"
    return next((kind for prefix, kind in type_prefixes if sub.startswith(prefix)), "other")


def decorator_is_tool(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id == "tool"
    if isinstance(target, ast.Attribute):
        return target.attr == "tool"
    return False


def _tool_names(root: Path) -> set[str]:
    """收集工具声明中对用户公开的名称。"""
    names: set[str] = set()
    for folder in ("harnessvla", "environments", "toolkits"):
        target = root / folder
        if not target.is_dir():
            continue
        for path in target.rglob("*.py"):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in node.decorator_list:
                        if not decorator_is_tool(dec):
                            continue
                        explicit: str | None = None
                        if isinstance(dec, ast.Call):
                            for keyword in dec.keywords:
                                if keyword.arg == "name" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
                                    explicit = keyword.value.value
                        names.add(explicit or node.name)
                elif isinstance(node, ast.Call):
                    callee = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""
                    if callee != "Tool":
                        continue
                    explicit = None
                    for keyword in node.keywords:
                        if keyword.arg == "name" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
                            explicit = keyword.value.value
                    if explicit is not None:
                        names.add(explicit)
                    elif node.args:
                        first = node.args[0]
                        if isinstance(first, ast.Constant) and isinstance(first.value, str):
                            names.add(first.value)
                        elif isinstance(first, ast.Attribute):
                            names.add(first.attr)
                        elif isinstance(first, ast.Name):
                            names.add(first.id)
    return names


def json_keys(obj: object) -> set[str]:
    """递归收集 JSON 对象的字符串键。"""
    keys: set[str] = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str):
                keys.add(key)
            keys.update(json_keys(value))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(json_keys(item))
    return keys


def code_names(root: Path) -> frozenset[str]:
    """收集项目定义的类和函数，排除用户配置名称。"""
    defined: set[str] = set()
    keys: set[str] = set()
    for folder in ("harnessvla", "environments", "toolkits"):
        target = root / folder
        if not target.is_dir():
            continue
        for path in target.rglob("*.py"):
            defined.update(DEFINITION.findall(path.read_text(encoding="utf-8", errors="ignore")))
        for pattern in ("*.yaml", "*.yml"):
            for path in target.rglob(pattern):
                keys.update(yaml_key.findall(path.read_text(encoding="utf-8", errors="ignore")))
        for path in target.rglob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            except json.JSONDecodeError:
                continue
            keys.update(json_keys(data))
    allowed = keys | user_facing_names | _tool_names(root)
    return frozenset(n for n in defined - allowed if code_like.match(n))


def headings(lines: list[str]) -> list[tuple[int, str]]:
    """提取章节标题及其行号。"""
    found = []
    for index, (title, under) in enumerate(zip(lines, lines[1:]), 1):
        text = title.strip()
        if text and not text.startswith("..") and underline.match(under) and len(under.strip()) >= len(text) // 2:
            found.append((index, text))
    return found


def prose_rows(source: str) -> list[tuple[int, str]]:
    """遍历说明文字及其行号，跳过原样文本块。"""
    rows = []
    for block in check_rst_markup.prose_blocks(source):
        rows += list(zip(block.lines, block.text.split("\n")))
    return rows


def check_page(path: Path, rel: str, names: frozenset[str], new: bool) -> list[route.Finding]:
    """按页面类型选择写作检查规则。"""
    kind = page_type(rel)
    lang = "zh" if rel.startswith("docs/source-zh/") else "en"
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    rows = prose_rows(source)
    findings: list[route.Finding] = []

    def add(severity: str, line: int | None, rule: str, message: str) -> None:
        findings.append(route.Finding(severity, rel, line, rule, message))

    if kind in code_name_severity:
        for number, text in rows:
            for token in LITERAL.findall(text):
                token = token.strip().removesuffix("()")
                internal = (
                    token.startswith(("harnessvla/", "environments/", "toolkits/")) and ":" not in token and not token.endswith((".yaml", ".yml", ".json"))
                ) or ("/" not in token and not file_name.search(token) and any(part in names for part in token.split(".")))
                if not internal:
                    continue
                add(
                    code_name_severity[kind],
                    number,
                    "docs/code-name",
                    f"``{token}`` is HarnessVLA internal code that a reader never touches on this page; describe the CLI or user-visible behavior instead",
                )
            for raw_role in sphinx_api_role.findall(text):
                match = role_target.search(raw_role)
                target = (match[1] if match else raw_role).strip().lstrip("~").removesuffix("()")
                if target.startswith(("harnessvla.", "environments.", "toolkits.")) or any(part in names for part in target.split(".")):
                    add(
                        code_name_severity[kind],
                        number,
                        "docs/code-name",
                        f"Sphinx API role targeting ``{target}`` exposes HarnessVLA internal code on this page; describe the CLI or user-visible behavior instead",
                    )

    if kind not in ("reference", "development"):
        for number, title in headings(lines):
            if "``" not in title:
                continue
            add("minor", number, "docs/heading", "name the task or idea, not a code identifier")

    if new and simulator_page.match(rel):
        titles = {title for _, title in headings(lines)}
        missing = [s for s in simulator_required[lang] if s not in titles]
        if not any(opt in titles for opt in simulator_install[lang]):
            missing.append(" / ".join(simulator_install[lang]))
        if missing:
            add("major", None, "docs/structure", f"a simulator guide needs the sections: {', '.join(missing)}")

    for number, text in rows:
        if lang == "en":
            for match in en_phrases.finditer(text):
                add("minor", number, "docs/en-style", f"cut or replace {match[0]!r} (rules/english.md)")
        else:
            plain = MARKUP.sub(" ", text)
            for pattern, advice in zh_patterns:
                if not pattern.search(plain):
                    continue
                add("minor", number, "docs/zh-style", f"{advice} (rules/chinese.md)")
    return findings
