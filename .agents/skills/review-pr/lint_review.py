#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 校验 PR 审查载荷及行内评论结构。脚本也包含提交审查的命令能力。
"""检查并提交符合仓库格式的 PR 评审。"""

from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import cached_property

recommendations = ("Ready for senior review", "Changes requested", "Blocked")
severities = ("critical", "major", "minor")
categories = ("correctness", "design", "reuse", "tests", "docs", "docs-style", "style")
statuses = ("confirmed", "unresolved")
POSTED = ("inline", "here", "thread")
REPRODUCTION, FINDINGS = "### Reproduction", "### Findings"
SECTIONS = (REPRODUCTION, FINDINGS)
repro_labels = ("- Result:", "- Setup:")
repro_statuses = ("**Passed**", "**Failed**", "**Partial**", "**Not run**")
no_findings = "No findings."
table_columns = 7  # ID, Severity, Category, Location, Summary, Status, Posted
max_body = 65536  # GitHub rejects a longer review body
EVENTS = ("COMMENT", "REQUEST_CHANGES", "APPROVE")
fix_lead = "Suggested fix:"
evidence_lead = "Evidence:"
walkthrough_lead = "Code walkthrough:"
TEMPLATE = """\
**<Recommendation>** · <n critical, n major, n minor, or no findings> · head `<sha7>` · base `main@<sha7>`

<One short sentence: what blocks merge, or why it is ready.>

### Reproduction

- Result: **<Passed | Failed | Partial | Not run>** — <one short sentence: bounded functional status and native task result vs. baseline, or first blocker / what is missing>
- Setup: <hardware and command/config run; or what a run needs if not run>

### Findings

| ID | Severity | Category | Location | Summary | Status | Posted |
|---|---|---|---|---|---|---|
| F1 | critical | correctness | `harnessvla/x.py:42` | <one line> | confirmed | inline |
| F2 | major | docs | `docs/source-zh/...` | <one line> | confirmed | here |

#### F2 · major · docs: <plain title>

<what it tries to do, what happens instead, and why it matters, in 1-3 plain sentences>

Suggested fix: <one sentence, then a code block when code changes>

Evidence: <one line: command and result, or trace; for unresolved, what settles it>
"""
payload_keys = {"commit_id", "event", "body", "comments"}
comment_keys = {"path", "line", "side", "start_line", "start_side", "body"}
max_comment_prose = 1000
max_minor_findings = 5
max_repro_bullet = 300


@dataclass(frozen=True)
class Finding:
    level: str  # "ERROR" | "WARN"
    where: str
    message: str


class Markdown:
    """检查 GitHub 评论的文本格式。"""

    FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
    BLOCK = re.compile(r"^\s*([#|>]|[-*+] |\d+[.)] |<)")
    HEADING = re.compile(r"^(#{1,6})\s")
    # A tag, an HTML comment, or a <placeholder> left from the template.
    HTML = re.compile(r"<!--|</?[A-Za-z][\w-]*(\s[^<>]*)?/?>")
    CODE_SPAN = re.compile(r"(`+).+?\1")
    HEDGING = re.compile(
        r"\b(you might want to|you may want to|perhaps consider|"
        r"consider (?:using|adding|changing|updating|removing)|"
        r"it might be worth|it is worth noting|just a small)\b",
        re.IGNORECASE,
    )

    @classmethod
    def unclosed_fence(cls, text: str) -> int | None:
        """返回未闭合代码围栏的起始行号。"""
        fence, opened_at = "", None
        for n, line in enumerate(text.splitlines(), 1):
            match = cls.FENCE.match(line)
            if not fence:
                if match:
                    fence, opened_at = match[1], n
            elif match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
                fence, opened_at = "", None
        return opened_at

    @classmethod
    def unfenced(cls, text: str) -> list[tuple[int, str]]:
        """遍历代码围栏之外的行及其行号。"""
        out, fence = [], ""
        for n, line in enumerate(text.splitlines(), 1):
            match = cls.FENCE.match(line)
            if not fence:
                if match:
                    fence = match[1]
                else:
                    out.append((n, line))
            elif match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
                fence = ""
        return out

    @classmethod
    def wrapped(cls, text: str) -> list[int]:
        """找出延续上一段落的行。"""
        hits, prev_n, prev_prose = [], -1, False
        for n, line in cls.unfenced(text):
            stripped = line.strip()
            if prev_prose and n == prev_n + 1 and stripped and not cls.BLOCK.match(line):
                hits.append(n)
            prev_n = n
            prev_prose = bool(stripped) and not stripped.startswith(("#", "|", "<"))
        return hits

    @classmethod
    def prose_length(cls, text: str) -> int:
        return sum(len(line.strip()) for _, line in cls.unfenced(text))


class PullRequest:
    """读取评审所对应的 PR 状态。"""

    HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    def __init__(self, repo: str, number: int) -> None:
        self.repo = repo
        self.number = number

    @staticmethod
    def gh(*args: str, stdin: str | None = None) -> str:
        process = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True, check=False)
        if process.returncode != 0:
            sys.exit(f"error: gh {' '.join(args[:2])} failed: {process.stderr.strip()}")
        return process.stdout

    def api_items(self, endpoint: str, jq: str) -> list[dict]:
        out = self.gh("api", endpoint, "--paginate", "--jq", jq)
        return [json.loads(line) for line in out.splitlines() if line.strip()]

    @cached_property
    def head_sha(self) -> str:
        out = self.gh("pr", "view", str(self.number), "--repo", self.repo, "--json", "headRefOid")
        return json.loads(out)["headRefOid"]

    @cached_property
    def diff_lines(self) -> dict[tuple[str, str], dict[int, int]]:
        """将可评论行映射到差异块索引。"""
        files = self.api_items(f"repos/{self.repo}/pulls/{self.number}/files", ".[] | {filename, patch}")
        lines: dict[tuple[str, str], dict[int, int]] = {}
        for file in files:
            right = lines.setdefault((file["filename"], "RIGHT"), {})
            left = lines.setdefault((file["filename"], "LEFT"), {})
            self.parse_patch(file.get("patch") or "", left, right)
        return lines

    @classmethod
    def parse_patch(cls, patch: str, left: dict, right: dict) -> None:
        hunk, old, new = -1, 0, 0
        for line in patch.splitlines():
            match = cls.HUNK.match(line)
            if match:
                hunk, old, new = hunk + 1, int(match[1]), int(match[2])
            elif line.startswith("+"):
                right[new], new = hunk, new + 1
            elif line.startswith("-"):
                left[old], old = hunk, old + 1
            elif not line.startswith("\\"):
                left[old], right[new] = hunk, hunk
                old, new = old + 1, new + 1

    @cached_property
    def _top_level_comments(self) -> list[dict]:
        """读取 PR 的全部顶层评审评论。"""
        return [
            c
            for c in self.api_items(
                f"repos/{self.repo}/pulls/{self.number}/comments",
                '.[] | {path, side: (.side // "RIGHT"), line, original_line, user: .user.login, in_reply_to_id}',
            )
            if c["in_reply_to_id"] is None
        ]

    @cached_property
    def commented_lines(self) -> dict[tuple[str, str, int], str]:
        """将有效评审线程的位置映射到作者。"""
        return {(comment["path"], comment["side"], comment["line"]): comment["user"] for comment in self._top_level_comments if comment["line"] is not None}

    @cached_property
    def thread_lines(self) -> dict[tuple[str, str, int], str]:
        """将全部评审线程的位置映射到作者。"""
        return {
            (comment["path"], comment["side"], comment["line"] if comment["line"] is not None else comment["original_line"]): comment["user"]
            for comment in self._top_level_comments
            if (comment["line"] if comment["line"] is not None else comment["original_line"]) is not None
        }

    def review_comments(self, review_id: int) -> list[dict]:
        """读取已提交评审的行内评论及其位置。"""
        return self.api_items(
            f"repos/{self.repo}/pulls/{self.number}/comments",
            f".[] | select(.pull_request_review_id == {review_id}"
            " and .in_reply_to_id == null) | {path, "
            "line: (.original_line // .line), "
            "start_line: (.original_start_line // .start_line), "
            'side: (.side // "RIGHT"), '
            'start_side: (.start_side // .side // "RIGHT"), body}',
        )

    def update(self, review_id: int, body: str) -> str:
        endpoint = f"repos/{self.repo}/pulls/{self.number}/reviews/{review_id}"
        out = self.gh("api", "-X", "PUT", endpoint, "--input", "-", stdin=json.dumps({"body": body}))
        return json.loads(out)["html_url"]

    def post(self, payload: dict) -> str:
        endpoint = f"repos/{self.repo}/pulls/{self.number}/reviews"
        out = self.gh("api", "-X", "POST", endpoint, "--input", "-", stdin=json.dumps(payload))
        return json.loads(out)["html_url"]


@dataclass(frozen=True)
class Row:
    """表示问题表中的一行。"""

    n: int
    id: str
    severity: str
    category: str
    location: str
    posted: str


@dataclass
class Section:
    """表示单个问题的详细说明段落。"""

    n: int
    severity: str
    category: str
    lines: list[str]


class ReviewLinter:
    """检查评审内容是否符合输出格式。"""

    VERDICT = re.compile(r"^\*\*(" + "|".join(map(re.escape, recommendations)) + r")\*\*")
    ROW = re.compile(r"^\|\s*F\d+\s*\|")
    FINDING = re.compile(r"^#### (F\d+) · ([\w-]+) · ([\w-]+): \S")
    INLINE_HEADING = re.compile(r"^\*\*(F\d+) · ([\w-]+) · ([\w-]+): \S.*\*\*$")
    LOCATION = re.compile(r"`([^`:\s]+):(\d+)(?:-(\d+))?`")

    def __init__(self, payload: object, pr: PullRequest | None) -> None:
        self.payload = payload
        self.pr = pr
        self.findings: list[Finding] = []

    def error(self, where: str, message: str) -> None:
        self.findings.append(Finding("ERROR", where, message))

    def warn(self, where: str, message: str) -> None:
        self.findings.append(Finding("WARN", where, message))

    def run(self) -> list[Finding]:
        if not isinstance(self.payload, dict):
            self.error("payload", "must be a JSON object")
            return self.findings
        comments = self.payload.get("comments", [])
        if not isinstance(comments, list):
            self.error("comments", "must be a list (omit it or use [] for no comments)")
            return self.findings

        extra = set(self.payload) - payload_keys
        if extra:
            self.error("payload", f"unknown keys {sorted(extra)}; expected {sorted(payload_keys)}")
        if self.payload.get("event", "COMMENT") not in EVENTS:
            self.error("payload", f"event must be one of {EVENTS}, found {self.payload['event']!r}")
        if "commit_id" in self.payload:
            commit_id = self.payload["commit_id"]
            if not isinstance(commit_id, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", commit_id):
                self.error("commit_id", "must be a 40-character hexadecimal commit SHA")
            elif self.pr and commit_id.lower() != self.pr.head_sha.lower():
                self.error("commit_id", f"{commit_id[:7]} is not the PR head {self.pr.head_sha[:7]}; re-check the findings on the new head")
        self.check_body(self.payload.get("body"))
        seen: set[tuple[str, str, int]] = set()
        for index, comment in enumerate(comments, 1):
            self.check_comment(index, comment, seen)
        return self.findings

    def check_prose(self, where: str, text: str) -> None:
        opened_at = Markdown.unclosed_fence(text)
        if opened_at is not None:
            self.error(where, f"line {opened_at} opens a code fence that is never closed")
        for n in Markdown.wrapped(text):
            self.error(where, f"line {n} is hard-wrapped; GitHub renders it as a line break, so keep each paragraph on one line")
        for n, line in Markdown.unfenced(text):
            stripped = Markdown.CODE_SPAN.sub("", line)
            match = Markdown.HTML.search(stripped)
            if match:
                self.error(where, f"line {n} holds HTML or an unfilled template placeholder ({match[0][:40]!r}); write plain Markdown")
            h = Markdown.HEDGING.search(stripped)
            if h:
                self.warn(where, f"line {n} uses hedging or filler ({h[0]!r}); state the issue and fix directly")

    def check_body(self, body: object) -> None:
        if not isinstance(body, str):
            self.error("body", "must be a string")
            return
        self.check_prose("body", body)
        if len(body) > max_body:
            self.error("body", f"body is {len(body)} characters and GitHub accepts at most {max_body}; shorten the walkthroughs")
        lines = Markdown.unfenced(body)
        self.check_verdict(lines)
        sections: list[tuple[str, list[tuple[int, str]]]] = []
        for n, line in lines:
            match = Markdown.HEADING.match(line)
            if match and len(match[1]) <= 3:
                sections.append((line.strip(), []))
            elif sections:
                sections[-1][1].append((n, line))
        found = [heading for heading, _ in sections]
        if found != list(SECTIONS):
            self.error("body", f"sections must be {list(SECTIONS)} in this order, found {found}; use #### inside a section")
        content = dict(reversed(sections))
        rows = self.check_findings(content.get(FINDINGS, []), body.splitlines())
        self.check_inline_rows(rows)
        if REPRODUCTION in content:
            self.check_reproduction(content[REPRODUCTION])

    def check_verdict(self, lines: list[tuple[int, str]]) -> None:
        first = next((line.strip() for _, line in lines if line.strip()), "")
        if not self.VERDICT.match(first):
            choices = ", ".join(f"**{r}**" for r in recommendations)
            self.error("body", f"the first line must start with one bold recommendation ({choices}), found {first[:60]!r}")
        elif sum(r in first for r in recommendations) > 1:
            self.error("body", "the verdict line names several recommendations; state one")

    def check_findings(self, lines: list[tuple[int, str]], raw_lines: list[str]) -> list[Row]:
        """核对问题表与详细说明是否一致。"""
        rows: list[Row] = []
        sections: dict[str, Section] = {}
        current: Section | None = None
        for n, line in lines:
            if line.startswith("#### "):
                match = self.FINDING.match(line)
                current = None
                if not match:
                    self.error("body", f"line {n}: a #### heading in Findings must read 'F<n> · <severity> · <category>: <title>'")
                elif match[1] in sections:
                    self.error("body", f"line {n}: {match[1]} has a second section")
                else:
                    current = sections[match[1]] = Section(n, match[2], match[3], [])
            elif current is not None:
                current.lines.append(line)
            elif not sections and self.ROW.match(line):
                rows.append(self.parse_row(n, line))
        if not rows and not sections:
            if no_findings not in "\n".join(line for _, line in lines):
                self.error("body", f"Findings lists no finding; write '{no_findings}' and what was checked")
            return rows
        ranks = [severities.index(r.severity) for r in rows if r.severity in severities]
        if ranks != sorted(ranks):
            self.warn("body", "list the findings by severity, most severe first")
        minor_count = sum(1 for r in rows if r.severity == "minor")
        if minor_count > max_minor_findings:
            self.warn("body", f"review lists {minor_count} minor findings; merge or drop low-value nitpicks so major issues stay in focus")
        starts = sorted(s.n for s in sections.values())
        next_start = {start: starts[i + 1] - 1 if i + 1 < len(starts) else len(raw_lines) for i, start in enumerate(starts)}
        seen: set[str] = set()
        for row in rows:
            if row.id in seen:
                self.error("body", f"line {row.n}: {row.id} has a second table row")
            seen.add(row.id)
            section = sections.get(row.id)
            if row.posted == "inline":
                if section is not None:
                    self.error("body", f"line {section.n}: {row.id} is posted inline; do not repeat it as a section in the main comment")
                continue
            if row.posted == "thread":
                if section is not None:
                    self.error("body", f"line {section.n}: {row.id} is replied on an existing thread; do not repeat it as a section in the main comment")
                continue
            if section is None:
                self.error("body", f"{row.id} is posted here but has no '#### {row.id} · ...' section")
                continue
            if (section.severity, section.category) != (row.severity, row.category):
                self.error(
                    "body", f"line {section.n}: the {row.id} heading says {section.severity} {section.category}, the table says {row.severity} {row.category}"
                )
            self.check_section(row, section, raw_lines[section.n : next_start[section.n]])
        for fid, section in sections.items():
            if fid not in seen:
                self.error("body", f"line {section.n}: {fid} has a section but no table row")
        return rows

    def parse_row(self, n: int, line: str) -> Row:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != table_columns:
            self.error(
                "body", f"line {n}: a findings row needs {table_columns} cells (ID, Severity, Category, Location, Summary, Status, Posted), found {len(cells)}"
            )
            cells += [""] * table_columns
        fid, severity, category, location, _, status, posted = cells[:table_columns]
        for value, allowed, column in (
            (severity, severities, "Severity"),
            (category, categories, "Category"),
            (status, statuses, "Status"),
            (posted, POSTED, "Posted"),
        ):
            if value not in allowed:
                self.error("body", f"line {n}: {fid} {column} must be one of {allowed}, found {value!r}")
        return Row(n, fid, severity, category, location, posted)

    def check_section(self, row: Row, section: Section, raw_slice: list[str]) -> None:
        text = "\n".join(line.strip() for line in section.lines)
        where = f"body {row.id}"
        if not any(line.startswith(evidence_lead) and line[len(evidence_lead) :].strip() for line in text.splitlines()):
            self.error(where, f"the section needs an '{evidence_lead}' paragraph")
        if fix_lead not in text:
            self.error(where, f"a finding posted here needs a '{fix_lead}' paragraph")
        if any(line.strip() == walkthrough_lead for line in section.lines) and not any(Markdown.FENCE.match(line) for line in raw_slice):
            self.warn(where, f"'{walkthrough_lead}' has no fenced code block; quote the relevant lines under path:line")

    def check_inline_rows(self, rows: list[Row]) -> None:
        """匹配行内问题与评论，并检查沿用的评审线程。"""
        assert isinstance(self.payload, dict)
        comments = [(hit, c) for hit, c in enumerate(self.payload.get("comments") or []) if isinstance(c, dict)]
        matched: set[int] = set()
        for row in rows:
            if row.posted not in ("inline", "thread"):
                continue
            match = self.LOCATION.search(row.location)
            if not match:
                self.error(
                    f"body {row.id}", f"a{'n inline' if row.posted == 'inline' else ' thread'} finding's Location must be `path:line` or `path:start-end`"
                )
                continue
            path, start, end = match[1], int(match[2]), int(match[3] or match[2])
            if row.posted == "thread":
                if self.pr is not None:
                    threads = self.pr.thread_lines
                    if any((path, side, end) in threads for side in ("RIGHT", "LEFT")):
                        continue
                    if any(p == path for p, _, _ in threads):
                        self.warn(f"body {row.id}", f"marked 'thread' at {match[0]}, but no existing thread sits on line {end} of {path}")
                    else:
                        self.error(f"body {row.id}", f"marked 'thread' at {match[0]}, but no existing inline thread sits on {path}; post it inline or here")
                continue
            hits = [hit for hit, c in comments if c.get("path") == path and c.get("line") == end and (c.get("start_line") or end) == start]
            if not hits:
                self.error(f"body {row.id}", f"posted inline at {match[0]}, but no inline comment sits there")
            comment_by_idx = dict(comments)
            for hit in hits:
                raw_body = comment_by_idx[hit].get("body")
                first = next((line.strip() for line in (raw_body if isinstance(raw_body, str) else "").splitlines() if line.strip()), "")
                hm = self.INLINE_HEADING.match(first)
                if hm and (hm[1], hm[2], hm[3]) != (row.id, row.severity, row.category):
                    self.error(
                        f"comment {hit + 1} ({path}:{end})", f"heading says {hm[1]} {hm[2]} {hm[3]}, the table says {row.id} {row.severity} {row.category}"
                    )
            matched.update(hits)
        for hit, c in comments:
            if hit not in matched:
                self.error(
                    f"comment {hit + 1} ({c.get('path')}:{c.get('line')})",
                    "has no inline row in the findings table; every inline comment needs an inline row in the findings table",
                )

    def check_reproduction(self, lines: list[tuple[int, str]]) -> None:
        text = [line.strip() for _, line in lines]
        for label in repro_labels:
            matches = [t for t in text if t.startswith(label) and t[len(label) :].strip()]
            if not matches:
                self.error("body", f"Reproduction needs a '{label}' bullet")
                continue
            bullet = matches[0]
            content = bullet[len(label) :].strip()
            if label == "- Result:" and not content.startswith(repro_statuses):
                self.warn("body", f"start '- Result:' with one of {', '.join(repro_statuses)} so the outcome is clear at a glance")
            if not len(bullet) > max_repro_bullet:
                continue
            self.warn(
                "body",
                f"Reproduction '{label}' bullet is {len(bullet)} characters (limit {max_repro_bullet}); "
                "keep only outcome, key metrics, and essential hardware/command",
            )

    def check_comment(self, i: int, c: object, seen: set) -> None:
        if not isinstance(c, dict):
            self.error(f"comment {i}", "must be an object")
            return
        path, line, body = c.get("path"), c.get("line"), c.get("body")
        side = c.get("side", "RIGHT")
        where = f"comment {i} ({path}:{line})"
        extra = set(c) - comment_keys
        if extra:
            self.error(where, f"unknown keys {sorted(extra)}; expected {sorted(comment_keys)}")
        if not isinstance(body, str) or not body.strip():
            self.error(where, "body must be a non-empty string")
            return
        if not isinstance(path, str) or not isinstance(line, int):
            self.error(where, "needs a string path and an integer line")
            return
        start = c.get("start_line")
        if start is not None and (missing := {"side", "start_side"} - c.keys()):
            self.error(where, f"multi-line comment missing {', '.join(sorted(missing))}")
            return
        if side not in ("RIGHT", "LEFT") or c.get("start_side", side) != side:
            self.error(where, f"side and start_side must both be RIGHT or LEFT, found {side!r}")
        if start is not None and (not isinstance(start, int) or start >= line):
            self.error(where, f"start_line must be an integer below line {line}, found {start!r}")
        first = next((line.strip() for line in body.splitlines() if line.strip()), "")
        if not self.INLINE_HEADING.match(first):
            self.error(where, "start the inline comment with '**F<n> · <severity> · <category>: <title>**' matching its table row")
        if fix_lead not in body:
            self.error(where, f"every inline comment needs a '{fix_lead}' paragraph")
        if not any(line.strip().startswith(evidence_lead) and line.strip()[len(evidence_lead) :].strip() for _, line in Markdown.unfenced(body)):
            self.error(where, f"every inline comment needs an '{evidence_lead}' line")
        if "```suggestion" in body and side == "LEFT":
            self.error(where, "a suggestion block only applies to RIGHT-side (new) lines")
        self.check_prose(where, body)
        if Markdown.prose_length(body) > max_comment_prose:
            self.warn(where, f"prose is over {max_comment_prose} characters; keep the explanation to 1-3 sentences, a short fix, and a one-line Evidence")
        key = (path, side, line)
        if key in seen:
            self.warn(where, "another comment in this review sits on the same line; merge them")
        seen.add(key)
        if self.pr:
            self.check_location(where, path, side, start, line)

    def check_location(self, where: str, path: str, side: str, start: int | None, line: int) -> None:
        assert self.pr is not None
        lines = self.pr.diff_lines.get((path, side))
        if lines is None:
            self.error(where, "the PR does not change this file; post the finding in the main comment")
            return
        for n in (start, line):
            if n is not None and n not in lines:
                self.error(where, f"{side} line {n} is outside the diff hunks; GitHub rejects the whole review")
        if start in lines and line in lines and lines[start] != lines[line]:
            self.error(where, f"lines {start}-{line} span two diff hunks")
        author = self.pr.commented_lines.get((path, side, line))
        if author:
            self.warn(where, f"@{author} already has a thread on this line; reply there instead")


def report(findings: list[Finding], payload: object, checked_lines: bool) -> int:
    errors = [finding for finding in findings if finding.level == "ERROR"]
    warns = [finding for finding in findings if finding.level == "WARN"]
    if not errors and isinstance(payload, dict):
        n = len(payload.get("comments") or [])
        print(f"review: {payload.get('event', 'COMMENT')}, body + {n} inline comment(s)")
    print(f"{len(errors)} error(s), {len(warns)} warning(s)")
    for finding in errors + warns:
        print(f"[{finding.level[0]}] {finding.where}: {finding.message}")
    if not checked_lines:
        print("note: comment lines and existing threads were not checked; pass --pr")
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--repo", default="RLinf/RPent", help="owner/name of the PR's repo")
    sub = argument_parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("template", help="print the main-comment skeleton")
    for name, help_text in (("lint", "check a review payload"), ("post", "lint, then post"), ("update", "lint, then replace the body of a posted review")):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--pr", type=int, required=name != "lint", help="PR number")
        if name == "update":
            command.add_argument("--review", type=int, required=True, help="review id")
        command.add_argument("payload", help="review payload JSON file")
    command_line_options = argument_parser.parse_args(argv)

    if command_line_options.cmd == "template":
        print(TEMPLATE, end="")
        return 0

    with open(command_line_options.payload, encoding="utf-8") as file_handle:
        payload = json.load(file_handle)
    pr = PullRequest(command_line_options.repo, command_line_options.pr) if command_line_options.pr else None
    if command_line_options.cmd == "update":
        assert pr is not None
        if not isinstance(payload, dict) or not isinstance(payload.get("body"), str):
            return report([Finding("ERROR", "body", "must be a string")], payload, True)
        # Only the body changes; its findings table must match the inline
        # comments the review already holds, which sit on checked lines.
        update_payload = {"body": payload["body"], "comments": pr.review_comments(command_line_options.review)}
        status = report(ReviewLinter(update_payload, None).run(), update_payload, True)
        if not status:
            print(f"updated: {pr.update(command_line_options.review, update_payload['body'])}")
        return status
    status = report(ReviewLinter(payload, pr).run(), payload, pr is not None)
    if command_line_options.cmd == "lint" or status:
        return status
    assert pr is not None and isinstance(payload, dict)
    payload["commit_id"] = pr.head_sha
    payload.setdefault("event", "COMMENT")
    print(f"posted: {pr.post(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
