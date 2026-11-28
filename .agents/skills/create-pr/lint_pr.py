#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 检查 PR 标题、正文是否符合项目提交规则。
"""检查 PR 标题和正文是否符合贡献规范。"""

from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass, field

allowed_types = ("feat", "fix", "docs", "style", "refactor", "test", "chore", "perf", "build", "ci", "revert")

title_re = re.compile(r"^(?P<type>[a-zA-Z]+)(?:\((?P<scope>[^)]*)\))?(?P<bang>!?): (?P<desc>.+)$")

vague_scopes = {"new", "update", "updates", "change", "changes", "misc", "various", "code", "main", "all", "general", "tmp", "temp", "wip", "pr"}

# Section headings of HarnessVLA's .github/PULL_REQUEST_TEMPLATE.md, in order.
template_sections = (("Description", True), ("Testing", False), ("Manual verification", False), ("Checklist", True))

title_desc_max = 72
scope_re = re.compile(r"^[a-z0-9_-]+$")
non_ascii_re = re.compile(r"[^\x20-\x7e]")
description_max_words = 250

comment_re = re.compile(r"<!--.*?-->", re.DOTALL)
heading_re = re.compile(r"^(?P<indent>[ \t]*)(?P<hashes>#{1,6})\s+(?P<text>.*?)\s*:?\s*$")
fence_re = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
checked_re = re.compile(r"^\s*[-*]\s*\[[xX]\]")
unchecked_re = re.compile(r"^\s*[-*]\s*\[\s*\]")
list_re = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
issue_suffix_re = re.compile(r"\(#\d+\)\s*$")

ci_non_imperative = {
    "added",
    "adds",
    "adding",
    "updated",
    "updates",
    "updating",
    "fixed",
    "fixes",
    "fixing",
    "removed",
    "removes",
    "removing",
    "deleted",
    "deletes",
    "deleting",
}

past_tense_starts = ("added", "fixed", "updated", "removed", "changed", "refactored", "implemented", "supported", "improved")

past_tense_starts_imperative = {
    "added": "add",
    "fixed": "fix",
    "updated": "update",
    "removed": "remove",
    "changed": "change",
    "refactored": "refactor",
    "implemented": "implement",
    "supported": "support",
    "improved": "improve",
}

drops_e = {"updat", "remov", "delet", "creat", "mov", "renam", "merg"}


@dataclass
class Finding:
    level: str  # "ERROR" | "WARN"
    where: str  # "title" | "body"
    code: str
    message: str
    fix: str = ""


@dataclass
class Section:
    name: str
    start: int
    lines: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        stripped = comment_re.sub("", "\n".join(self.lines)).strip()
        return not stripped

    @property
    def text(self) -> str:
        return comment_re.sub("", "\n".join(self.lines)).strip()


def fence_mask_with_state(lines: Iterable[str]) -> tuple[list[bool], bool]:
    """标记各行是否位于代码块，并检查围栏闭合。"""
    mask: list[bool] = []
    fence = ""
    for line in lines:
        match = fence_re.match(line)
        if not fence:
            if match:
                fence = match.group(1)
                mask.append(True)
            else:
                mask.append(False)
        else:
            mask.append(True)
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence) and not match.group(2).strip():
                fence = ""
    return mask, bool(fence)


def fence_mask(lines: Iterable[str]) -> list[bool]:
    """返回各行是否位于代码围栏内。"""
    return fence_mask_with_state(lines)[0]


def strip_comments_outside_fences(text: str) -> str:
    """删除代码块外的 HTML 注释。"""
    lines = text.splitlines(keepends=True)
    in_code = fence_mask(ln.rstrip("\r\n") for ln in lines)
    chunks: list[str] = []
    prose_buf: list[str] = []
    for line, code in zip(lines, in_code):
        if code:
            if prose_buf:
                chunks.append(comment_re.sub("", "".join(prose_buf)))
                prose_buf = []
            chunks.append(line)
        else:
            prose_buf.append(line)
    if prose_buf:
        chunks.append(comment_re.sub("", "".join(prose_buf)))
    return "".join(chunks)


def split_sections(body: str) -> list[Section]:
    """按顶层标题拆分 PR 正文，保留代码块。"""
    lines = body.splitlines()
    in_code = fence_mask(lines)
    sections: list[Section] = []
    for index, line in enumerate(lines):
        if in_code[index]:
            if sections:
                sections[-1].lines.append(line)
            continue
        match = heading_re.match(line)
        if match and len(match.group("hashes")) <= 2:
            sections.append(Section(name=match.group("text").strip(), start=index))
        elif sections:
            sections[-1].lines.append(line)
    return sections


def find_section(sections: list[Section], name: str) -> Section | None:
    key = name.lower().rstrip(":?").strip()
    for sec in sections:
        if sec.name.lower().rstrip(":?").strip().startswith(key):
            return sec
    return None


def fetch_pr(number: str, repo: str = "RLinf/RPent") -> tuple[str, str]:
    """通过 gh 读取 PR 标题和正文。"""
    run_result = subprocess.run(["gh", "pr", "view", str(number), "--repo", repo, "--json", "title,body"], capture_output=True, text=True, check=False)
    if run_result.returncode != 0:
        sys.exit(f"error: gh pr view {number} failed:\n{run_result.stderr.strip()}")
    data = json.loads(run_result.stdout)
    return data["title"], (data.get("body") or "").replace("\r\n", "\n")


def imperative_of(word: str) -> str:
    """将常见过去式或第三人称动词转换为祈使形式。"""
    stem = word.lower()
    if stem in past_tense_starts_imperative:
        return past_tense_starts_imperative[stem]
    for suffix in ("ing", "ed", "es", "s"):
        if stem.endswith(suffix):
            base = stem[: -len(suffix)]
            return base + "e" if suffix in ("ing", "ed") and base in drops_e else base
    return stem


def check_title(title: str) -> list[Finding]:
    out: list[Finding] = []
    if not title.strip():
        return [Finding("ERROR", "title", "title-empty", "PR title is empty.")]

    bad = non_ascii_re.findall(title)
    if bad:
        out.append(
            Finding(
                "ERROR",
                "title",
                "title-non-ascii",
                f"Title contains non-ASCII characters: {''.join(sorted(set(bad)))!r}",
                "Use plain ASCII (32-126) — no smart quotes, em dashes, subscripts, or CJK.",
            )
        )

    match = title_re.match(title)
    if not match:
        out.append(
            Finding(
                "ERROR",
                "title",
                "title-format",
                f"Title is not Conventional Commits: {title!r}",
                "Rewrite as `<type>(<scope>): <description>`, e.g. `fix(toolkit): retain the original handler error`.",
            )
        )
        return out

    typ, scope, description = match.group("type"), match.group("scope"), match.group("desc")

    if typ.lower() not in allowed_types:
        out.append(Finding("ERROR", "title", "title-type", f"Unknown type {typ!r}.", "Use one of: " + ", ".join(allowed_types) + "."))
    elif typ != typ.lower():
        out.append(Finding("ERROR", "title", "title-type-case", f"Type {typ!r} must be lowercase."))

    if scope is not None:
        if not scope.strip():
            out.append(Finding("ERROR", "title", "title-scope-empty", "Empty scope `()`.", "Drop the parentheses or name the touched component."))
        elif not scope_re.match(scope):
            out.append(
                Finding(
                    "ERROR",
                    "title",
                    "title-scope-format",
                    f"Scope {scope!r} is not lowercase [a-z0-9_-].",
                    "Scopes take lowercase letters, digits, hyphens and underscores only.",
                )
            )
        elif scope in vague_scopes:
            out.append(
                Finding(
                    "WARN",
                    "title",
                    "title-scope-vague",
                    f"Scope {scope!r} says nothing about what changed.",
                    "Name the component the diff touches (e.g. `planner`, `toolkit`, `libero`, `efe`, `docs`) or drop the scope.",
                )
            )

    if len(description) > title_desc_max:
        out.append(
            Finding(
                "ERROR",
                "title",
                "title-desc-long",
                f"Description is {len(description)} chars; max is {title_desc_max} (the part after `: `, not the whole title).",
                "Say the single most important thing and move the rest into the Description section.",
            )
        )

    if description != description.rstrip():
        out.append(Finding("ERROR", "title", "title-trailing-space", "Drop the trailing space."))
    if re.search(r":\s{2,}", title):
        out.append(Finding("ERROR", "title", "title-colon-spacing", "Use exactly one space after the colon."))
    if "!" in description:
        out.append(
            Finding(
                "ERROR",
                "title",
                "title-bang-position",
                "`!` may only appear right before the colon as the breaking-change marker — never inside the description.",
            )
        )

    description = description.strip()
    if description.endswith("."):
        out.append(Finding("ERROR", "title", "title-period", "Drop the trailing period."))

    first = description.split()[0] if description.split() else ""
    if not re.match(r"^[a-z]", description):
        out.append(Finding("ERROR", "title", "title-capital", f"Description must start with a lowercase a-z, not {first!r}."))
    if first.lower() in ci_non_imperative:
        out.append(Finding("ERROR", "title", "title-mood", f"Use the imperative mood, not {first!r} (e.g. {imperative_of(first)})."))
    elif first.lower() in past_tense_starts:
        out.append(Finding("WARN", "title", "title-mood", f"Use the imperative mood, not {first!r} (e.g. {imperative_of(first)})."))
    if description.lower().startswith(("this pr", "pr ", "a pr")):
        out.append(Finding("WARN", "title", "title-throat-clearing", "Drop the 'this PR' preamble."))
    if issue_suffix_re.search(description):
        out.append(Finding("WARN", "title", "title-pr-number", "Drop the trailing `(#N)`; GitHub appends it on squash-merge."))
    return out


def line_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def continues_list(lines: list[str], i: int, in_code: list[bool]) -> bool:
    """判断指定行是否延续 Markdown 列表项。"""
    for index in range(i - 1, -1, -1):
        if in_code[index]:
            return False
        if not lines[index].strip():
            continue
        if list_re.match(lines[index]):
            return line_indent(lines[i]) > line_indent(lines[index])
        return False
    return False


def check_tables(lines: list[str], in_code: list[bool]) -> list[Finding]:
    """检查 Markdown 表格各行缩进是否一致。"""
    out: list[Finding] = []
    block: list[int] = []

    def flush(rows: list[int]) -> None:
        if len(rows) < 2:
            return
        indents = {line_indent(lines[row]) for row in rows}
        if len(indents) > 1:
            out.append(
                Finding(
                    "ERROR",
                    "body",
                    "body-table-indent",
                    f"Table at line {rows[0] + 1} mixes row indentation {sorted(indents)} — GitHub will not render it as a table.",
                    "Give every row of the table the same (preferably zero) indentation.",
                )
            )
        elif indents and min(indents) >= 4:
            out.append(
                Finding(
                    "ERROR",
                    "body",
                    "body-table-indent",
                    f"Table at line {rows[0] + 1} is indented {min(indents)} spaces — it renders as a code block.",
                    "Un-indent the table.",
                )
            )

    for i, line in enumerate(lines):
        if not in_code[i] and line.strip().count("|") >= 2:
            block.append(i)
        else:
            flush(block)
            block = []
    flush(block)
    return out


def check_indentation(body: str) -> list[Finding]:
    """检查正文是否被整体缩进。"""
    out: list[Finding] = []
    lines = body.splitlines()
    in_code = fence_mask(lines)

    indented_headings = [i for i, line in enumerate(lines) if not in_code[i] and (m := heading_re.match(line)) and m.group("indent")]
    if indented_headings:
        out.append(
            Finding(
                "ERROR",
                "body",
                "body-indented-heading",
                f"{len(indented_headings)} template heading(s) have leading whitespace (first at line {indented_headings[0] + 1}).",
                "Strip the indent — run `lint_pr.py fix` and repost the body.",
            )
        )

    prose = [i for i, line in enumerate(lines) if not in_code[i] and line.strip() and not heading_re.match(line)]
    if prose:
        indented = [i for i in prose if line_indent(lines[i]) and not continues_list(lines, i, in_code)]
        if len(indented) >= max(4, 0.3 * len(prose)):
            out.append(
                Finding(
                    "ERROR",
                    "body",
                    "body-indented",
                    f"{len(indented)}/{len(prose)} prose lines start with whitespace — the body was pasted with a uniform indent.",
                    "Run `lint_pr.py fix` to de-indent, then repost.",
                )
            )

    out.extend(check_tables(lines, in_code))
    return out


def check_body(body: str, *, docs_only: bool = False) -> list[Finding]:
    out: list[Finding] = []
    if not body.strip():
        return [Finding("ERROR", "body", "body-empty", "PR body is empty.", "Start from `lint_pr.py template`.")]

    out.extend(check_indentation(body))

    lines = body.splitlines()
    in_code, unclosed_fence = fence_mask_with_state(lines)
    if unclosed_fence:
        out.append(Finding("ERROR", "body", "body-fence", "Unbalanced code fence — later text is swallowed."))

    sections = split_sections(body)

    for name, must_fill in template_sections:
        sec = find_section(sections, name)
        if sec is None:
            out.append(
                Finding(
                    "ERROR" if must_fill else "WARN",
                    "body",
                    "section-missing",
                    f"Template section `## {name}` is missing.",
                    "Keep every heading from .github/PULL_REQUEST_TEMPLATE.md, even when a section is short.",
                )
            )
            continue
        if not (must_fill and sec.is_empty):
            continue
        out.append(
            Finding(
                "ERROR", "body", "section-empty", f"Required section `## {name}` is empty.", "Fill in `## Description` and `## Checklist` before submitting."
            )
        )

    positions = [sec.start for name, _ in template_sections if (sec := find_section(sections, name)) is not None]
    if len(positions) > 1 and positions != sorted(positions):
        out.append(Finding("WARN", "body", "section-order", "Template sections are out of template order."))

    if sections:
        head = comment_re.sub("", "\n".join(lines[: sections[0].start])).strip()
        if head:
            out.append(
                Finding(
                    "WARN", "body", "body-preamble", f"{len(head.split())} word(s) sit above the first `##` heading.", "Move that text into `## Description`."
                )
            )

    checklist = find_section(sections, "Checklist")
    if checklist is not None:
        checked = [line for line in checklist.lines if checked_re.match(line)]
        boxes = checked + [line for line in checklist.lines if unchecked_re.match(line)]
        if not boxes:
            out.append(
                Finding("ERROR", "body", "checkbox-missing", "`## Checklist` has no checkboxes.", "Paste the list back from .github/PULL_REQUEST_TEMPLATE.md.")
            )
        elif not checked:
            out.append(
                Finding(
                    "ERROR",
                    "body",
                    "checkbox-unticked",
                    "Nothing is ticked in `## Checklist`.",
                    "Tick every box that applies; an all-empty list reads as 'not self-reviewed'.",
                )
            )

    description = find_section(sections, "Description")
    if description is not None and not description.is_empty:
        words = len(description.text.split())
        if words > description_max_words:
            out.append(
                Finding(
                    "WARN",
                    "body",
                    "description-bloated",
                    f"`## Description` is {words} words.",
                    f"Trim to <= {description_max_words}: one sentence on what changed, then a bullet per user-visible change.",
                )
            )
        bullets = [line for line in description.lines if list_re.match(line)]
        if len(bullets) > 12:
            out.append(
                Finding("WARN", "body", "description-bullets", f"{len(bullets)} bullets in `## Description`.", "Group them; a reviewer scans, not reads.")
            )

    tested = find_section(sections, "Testing")
    if tested is not None and tested.is_empty and not docs_only:
        out.append(Finding("WARN", "body", "tested-empty", "`## Testing` is empty.", "List the exact commands you ran and their results."))

    comments = comment_re.findall(body)
    if len(comments) >= 3:
        out.append(
            Finding(
                "WARN",
                "body",
                "body-comments",
                f"{len(comments)} template `<!-- ... -->` hints are still in the body.",
                "Delete the hints once each section is written.",
            )
        )

    in_code = fence_mask(lines)
    wrapped = 0
    for index in range(len(lines) - 1):
        a, b = lines[index], lines[index + 1]
        if in_code[index] or in_code[index + 1]:
            continue
        if heading_re.match(a) or heading_re.match(b) or list_re.match(b):
            continue
        if a.strip() and b.strip() and 40 <= len(a.rstrip()) <= 90 and not a.rstrip().endswith((".", ":", "|")):
            wrapped += 1
    if wrapped >= 6:
        out.append(
            Finding(
                "WARN",
                "body",
                "body-hardwrap",
                f"~{wrapped} hard-wrapped prose lines.",
                "GitHub reflows paragraphs; one line per paragraph survives edits and diffs better.",
            )
        )
    return out


def unwrap_paragraphs(text: str) -> str:
    """将硬换行说明合并为单行段落。"""
    lines = text.splitlines()
    in_code = fence_mask(lines)
    out: list[str] = []
    for index, line in enumerate(lines):
        joinable = (
            out
            and not in_code[index]
            and line.strip()
            and out[-1].strip()
            and not heading_re.match(line)
            and not list_re.match(line)
            and "|" not in line
            and not heading_re.match(out[-1])
            and not list_re.match(out[-1])
            and "|" not in out[-1]
            and not (index and in_code[index - 1])
        )
        if joinable:
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
    return "\n".join(out)


def fix_body(body: str, *, unwrap: bool = False) -> str:
    """移除正文统一缩进和模板提示。"""
    lines = body.replace("\r\n", "\n").splitlines()
    in_code = fence_mask(lines)

    mangled = any(f.code in ("body-indented-heading", "body-indented") for f in check_indentation(body))
    if mangled:
        positives = [line_indent(line) for i, line in enumerate(lines) if not in_code[i] and line.strip() and line_indent(line) > 0]
        offset = min(positives) if positives else 0
    else:
        offset = 0

    out = []
    for i, line in enumerate(lines):
        fixed = line[offset:] if offset and line_indent(line) >= offset else line
        if in_code[i]:
            out.append(fixed)
            continue
        if heading_re.match(fixed) or fixed.strip().count("|") >= 2:
            fixed = fixed.lstrip()
        out.append(fixed.rstrip())

    text = strip_comments_outside_fences("\n".join(out))
    if unwrap:
        text = unwrap_paragraphs(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


TEMPLATE = """\
## Description

<one sentence: what this PR changes and where>

- <user-visible change 1>
- <user-visible change 2>

## Testing

- `<exact command run>` (<result>)

## Manual verification

Not needed

## Checklist

- [ ] My code follows the code style of this project.
- [ ] I have updated related documentation when needed.
- [ ] I have added tests to cover my changes when needed.
- [ ] All new and existing tests passed.
"""


def report(findings: list[Finding], *, title: str, quiet: bool, scope: str) -> int:
    errors = [finding for finding in findings if finding.level == "ERROR"]
    warns = [finding for finding in findings if finding.level == "WARN"]

    print(f"PR title: {title}")
    print(f"{len(errors)} error(s), {len(warns)} warning(s)\n")
    for finding in errors + warns:
        mark = "E" if finding.level == "ERROR" else "W"
        print(f"[{mark}] {finding.where}/{finding.code}: {finding.message}")
        if finding.fix and not quiet:
            for line in textwrap.wrap(finding.fix, 74):
                print(f"      -> {line}")
    if not findings:
        print(f"clean — {scope} checked, nothing to fix against CONTRIBUTING.md\nand .github/PULL_REQUEST_TEMPLATE.md.")
    return 1 if errors else 0


def load(args: argparse.Namespace) -> tuple[str, str]:
    if args.pr:
        return fetch_pr(args.pr, repo=args.repo)
    title = args.title or ""
    body = ""
    if args.body_file:
        with open(args.body_file, encoding="utf-8") as file_handle:
            body = file_handle.read().replace("\r\n", "\n")
    return title, body


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--repo", default="RLinf/RPent", help="owner/name of the PR's repo")
    sub = argument_parser.add_subparsers(dest="cmd", required=True)

    lint = sub.add_parser("lint", help="check a PR or a draft")
    lint.add_argument("--pr", help="PR number (fetched with `gh pr view`)")
    lint.add_argument("--title", help="draft title")
    lint.add_argument("--body-file", help="file holding the draft body")
    lint.add_argument("--docs-only", action="store_true", help="skip the testing-section warning")
    lint.add_argument("--quiet", action="store_true", help="omit the suggested fixes")

    fix = sub.add_parser("fix", help="print a de-indented, hint-free body")
    fix.add_argument("--pr", help="PR number")
    fix.add_argument("--body-file", help="file holding the body")
    fix.add_argument("--unwrap", action="store_true", help="also join hard-wrapped prose into one line per paragraph")

    sub.add_parser("template", help="print the filled-in skeleton")

    command_line_options = argument_parser.parse_args(argv)

    if command_line_options.cmd == "template":
        print(TEMPLATE, end="")
        return 0

    if command_line_options.cmd == "fix":
        if command_line_options.pr:
            _, body = fetch_pr(command_line_options.pr, repo=command_line_options.repo)
        elif command_line_options.body_file:
            with open(command_line_options.body_file, encoding="utf-8") as file_handle:
                body = file_handle.read()
        else:
            sys.exit("error: fix needs --pr or --body-file")
        print(fix_body(body, unwrap=command_line_options.unwrap), end="")
        return 0

    check_t = command_line_options.pr is not None or command_line_options.title is not None
    check_b = command_line_options.pr is not None or command_line_options.body_file is not None
    if not check_t and not check_b:
        sys.exit("error: lint needs --pr, or --title and/or --body-file")

    title, body = load(command_line_options)
    findings: list[Finding] = []
    if check_t:
        findings += check_title(title)
    if check_b:
        findings += check_body(body, docs_only=command_line_options.docs_only)
    scope = " and ".join(part for part, on in (("title", check_t), ("body", check_b)) if on)
    return report(findings, title=title or "(none given)", quiet=command_line_options.quiet, scope=scope)


if __name__ == "__main__":
    raise SystemExit(main())
