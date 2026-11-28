#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 检查 RST 行内标记与中英文相邻字符是否符合 docutils 规则。
"""检查 RST 行内标记是否符合解析规则。"""

from __future__ import annotations
import argparse
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

default_roots = ("docs/source-en", "docs/source-zh")

literal_directives = frozenset({"code", "code-block", "highlight", "literalinclude", "math", "parsed-literal", "raw", "sourcecode"})


def character_classes() -> tuple[re.Pattern[str], re.Pattern[str]]:
    """构造 docutils 行内标记使用的字符分类。"""
    try:
        from docutils.utils import punctuation_chars as pc
    except ImportError:  # pragma: no cover
        sys.exit("error: this check needs docutils; run 'pip install docutils'")

    prefix = re.compile("[\\s%s%s]" % (pc.openers, pc.delimiters))
    suffix = re.compile("[\\s\x00%s%s%s]" % (pc.closing_delimiters, pc.delimiters, pc.closers))
    return prefix, suffix


START_PREFIX_RE, END_SUFFIX_RE = character_classes()


@dataclass
class Finding:
    path: Path
    line: int
    level: str  # "ERROR" or "WARNING"
    marker: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: {self.level}: {self.message}"


@dataclass
class Block:
    """保存展平段落及其原始行号映射。"""

    text: str
    starts: list[int]
    lines: list[int]

    def line_of(self, index: int) -> int:
        line = self.lines[0]
        for start, number in zip(self.starts, self.lines):
            if start > index:
                break
            line = number
        return line


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def prose_blocks(source: str) -> list[Block]:
    """拆分文档段落并跳过原样文本块。"""
    lines = source.splitlines()
    blocks: list[Block] = []
    buffer: list[tuple[int, str]] = []
    skip_above: int | None = None
    pending_literal = False

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        text_parts, starts, numbers, cursor = [], [], [], 0
        for number, line in buffer:
            starts.append(cursor)
            numbers.append(number)
            text_parts.append(line)
            cursor += len(line) + 1
        blocks.append(Block("\n".join(text_parts), starts, numbers))
        buffer = []

    for number, line in enumerate(lines, start=1):
        stripped = line.strip()

        if skip_above is not None:
            if not stripped or _indent(line) > skip_above:
                continue
            skip_above = None

        if not stripped:
            flush()
            if pending_literal:
                skip_above = _indent(lines[number - 2]) if number >= 2 else 0
                pending_literal = False
            continue

        if stripped.startswith(".."):
            flush()
            name = stripped[2:].strip().split("::", 1)[0].strip()
            is_comment = "::" not in stripped[2:]
            if is_comment or name in literal_directives:
                skip_above = _indent(line)
            continue

        if stripped.startswith(">>>"):
            flush()
            skip_above = _indent(line)
            continue

        if re.match(r"^(?:\*\s+-\s+|[-*+]\s+|\d+[.)]\s+|:[\w-]+:)", stripped):
            flush()

        buffer.append((number, line))
        pending_literal = stripped.endswith("::")

    flush()
    return blocks


def _escaped(text: str, index: int) -> bool:
    backslashes = 0
    while index - backslashes - 1 >= 0 and text[index - backslashes - 1] == "\\":
        backslashes += 1
    return backslashes % 2 == 1


def _occurrences(text: str, marker: str) -> list[int]:
    found, index = [], text.find(marker)
    while index != -1:
        if not _escaped(text, index):
            found.append(index)
        index = text.find(marker, index + len(marker))
    return found


def valid_start(text: str, index: int, marker: str) -> bool:
    after = index + len(marker)
    if after >= len(text) or text[after].isspace():
        return False
    if index == 0:
        return True
    return START_PREFIX_RE.match(text[index - 1]) is not None


def valid_end(text: str, index: int, marker: str) -> bool:
    if index == 0 or text[index - 1].isspace():
        return False
    after = index + len(marker)
    if after >= len(text):
        return True
    return END_SUFFIX_RE.match(text[after]) is not None


def _describe(char: str) -> str:
    name = unicodedata.name(char, "unnamed")
    return f"{char!r} (U+{ord(char):04X} {name})"


markers = {"``": "Inline literal", "**": "Strong emphasis"}


def markers_in(text: str) -> list[tuple[int, str]]:
    """按顺序列出未转义的标记。"""
    found: list[tuple[int, str]] = []
    for marker in markers:
        for index in _occurrences(text, marker):
            if marker == "**" and (text[index : index + 3] == "***" or (index > 0 and text[index - 1] == "*")):
                continue
            found.append((index, marker))
    return sorted(found)


def label(marker: str) -> str:
    return markers[marker]


def check_block(path: Path, block: Block) -> list[Finding]:
    """模拟 docutils 对单个段落的行内扫描。"""
    text = block.text
    findings: list[Finding] = []
    occurrences = markers_in(text)
    cursor = 0

    for order, (index, marker) in enumerate(occurrences):
        if index < cursor:
            continue
        later = [candidate for candidate, m in occurrences[order + 1 :] if m == marker]

        if not valid_start(text, index, marker):
            after = index + len(marker)
            partner = next((candidate for candidate in later if not text[candidate - 1].isspace()), None)
            if (
                partner is not None
                and index > 0
                and after < len(text)
                and not text[after].isspace()
                and START_PREFIX_RE.match(text[index - 1]) is None
                and ord(text[index - 1]) > 0x7F
            ):
                findings.append(
                    Finding(
                        path,
                        block.line_of(index),
                        "WARNING",
                        marker,
                        f"{label(marker)} start-string is preceded by "
                        f"{_describe(text[index - 1])}, so docutils does not see "
                        f"markup here and renders {marker!r} literally; "
                        f"insert an escaped space (backslash-space) before it",
                    )
                )
                cursor = partner + len(marker)
            continue

        candidates = [candidate for candidate in later if not text[candidate - 1].isspace()]
        if not candidates:
            continue
        valid = [candidate for candidate in candidates if valid_end(text, candidate, marker)]

        if not valid:
            offender = candidates[0] + len(marker)
            suffix = _describe(text[offender]) if offender < len(text) else "end of block"
            findings.append(
                Finding(
                    path,
                    block.line_of(index),
                    "ERROR",
                    marker,
                    f"{label(marker)} start-string without end-string: the closing "
                    f"{marker!r} is followed by {suffix}, which docutils does not "
                    f"accept; insert an escaped space (backslash-space) after it",
                )
            )
            cursor = candidates[0] + len(marker)
            continue

        if valid[0] != candidates[0]:
            offender = candidates[0] + len(marker)
            swallowed = text[candidates[0] + len(marker) : valid[0]].replace("\n", " ")
            findings.append(
                Finding(
                    path,
                    block.line_of(index),
                    "WARNING",
                    marker,
                    f"{label(marker)} closes late and silently swallows "
                    f"{swallowed.strip()!r}: the intended closing {marker!r} is "
                    f"followed by {_describe(text[offender])}; insert an escaped "
                    f"space (backslash-space) after it",
                )
            )
        cursor = valid[0] + len(marker)

    return findings


def check_file(path: Path) -> list[Finding]:
    source = path.read_text(encoding="utf-8")
    findings: list[Finding] = []
    for block in prose_blocks(source):
        findings += check_block(path, block)
    return sorted(findings, key=lambda f: (f.line, f.level))


def collect(targets: list[str]) -> list[Path]:
    paths: list[Path] = []
    for target in targets:
        candidate = Path(target)
        if candidate.is_dir():
            paths += sorted(candidate.rglob("*.rst"))
        elif candidate.is_file():
            paths.append(candidate)
        else:
            print(f"warning: {target} does not exist", file=sys.stderr)
    return paths


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("targets", nargs="*", default=list(default_roots), help="RST files or directories (default: docs/source-en docs/source-zh)")
    argument_parser.add_argument("--errors-only", action="store_true", help="report only build-breaking findings, not silent mis-renders")
    command_line_options = argument_parser.parse_args(argv)

    findings: list[Finding] = []
    for path in collect(command_line_options.targets or list(default_roots)):
        findings += check_file(path)
    if command_line_options.errors_only:
        findings = [f for f in findings if f.level == "ERROR"]

    for finding in findings:
        print(finding.format())

    errors = sum(1 for f in findings if f.level == "ERROR")
    warnings = len(findings) - errors
    if findings:
        print(f"\n{errors} error(s) that fail the Sphinx build, {warnings} warning(s) that silently mis-render.", file=sys.stderr)
    else:
        print("No inline-markup problems found.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
