#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 检查文档构建、标记语法、符号、链接、双语配对和写作规范。
"""检查文档构建、标记、引用和双语一致性。"""

from __future__ import annotations
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import check_doc_symbols  # noqa: E402
import route_project_checks as route  # noqa: E402
from build_docs import build, ensure_venv  # noqa: E402

REQUIREMENTS = route.REPO_ROOT / "docs" / "requirements.txt"
VENV = Path(os.environ.get("DOCS_VENV") or route.REPO_ROOT / ".docs-venv")


def ensure_docutils(argv: list[str] | None) -> None:
    """缺少 docutils 时切换到文档虚拟环境。"""
    try:
        import docutils  # noqa: F401
    except ImportError:  # pragma: no cover - re-exec into docs venv when docutils missing
        explicit = bool(os.environ.get("DOCS_VENV"))
        python = ensure_venv(VENV, REQUIREMENTS, explicit=explicit)
        args = sys.argv[1:] if argv is None else argv
        os.execv(str(python), [str(python), __file__, *args])


langs = {"docs/source-en/": "docs/source-zh/", "docs/source-zh/": "docs/source-en/"}
paired_root_docs = {"CONTRIBUTING.md": "CONTRIBUTING_zh.md", "CONTRIBUTING_zh.md": "CONTRIBUTING.md"}
rtd_link = re.compile(r"(?:rpent|harnessvla)\.readthedocs\.io/(?:en|zh-cn)/latest/rst_source/")
warning_at = re.compile(r"^(?P<path>/[^:\s]+)(?::(?P<line>\d+))?: (?:WARNING|ERROR|SEVERE): ")
list_marker = re.compile(r"^(?:\* -|[-*+]|#\.|\d+\.)\s+")
table_border = re.compile(r"^\s*=+(?:\s+=+)+\s*$")


def relative(path: str, root: Path | None = None) -> str:
    """将仓库内部路径转换为相对路径。"""
    base = root or route.REPO_ROOT
    try:
        return Path(path).resolve().relative_to(base).as_posix()
    except ValueError:
        return path


def counterpart(path: str) -> str | None:
    """查找同一文档的另一语言版本。"""
    if path in paired_root_docs:
        return paired_root_docs[path]
    for prefix, other in langs.items():
        if path.startswith(prefix):
            return other + path[len(prefix) :]
    return None


def check_parity(changes: list[route.Change] | tuple[route.Change, ...], root: Path | None = None) -> list[route.Finding]:
    base = root or route.REPO_ROOT
    changed = {c.path for c in changes}
    findings: list[route.Finding] = []
    for change in changes:
        other = counterpart(change.path)
        if other is None or not change.path.endswith((".rst", ".md")):
            continue
        exists = (base / other).exists()
        if change.status == "D" and exists and other not in changed:
            findings.append(route.Finding("major", change.path, None, "docs/parity", f"deleted, but {other} still exists"))
        elif change.status != "D" and not exists:
            findings.append(route.Finding("major", change.path, None, "docs/parity", f"{other} does not exist"))
        elif change.status != "D" and other not in changed:
            findings.append(route.Finding("minor", change.path, None, "docs/parity", f"changed while {other} did not; check whether it needs the same change"))
    return findings


def toctree_entries(path: Path) -> set[str]:
    """提取页面目录树中的目标路径。"""
    entries: set[str] = set()
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.strip() != ".. toctree::":
            continue
        indent = len(line) - len(line.lstrip())
        for body in lines[index + 1 :]:
            stripped = body.strip()
            if stripped and len(body) - len(body.lstrip()) <= indent:
                break
            if stripped and not stripped.startswith(":"):
                target = re.search(r"<([^>]+)>$", stripped)
                entries.add(target.group(1) if target else stripped)
    return entries


def check_toctrees(pages: list[str], root: Path | None = None) -> list[route.Finding]:
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    pairs = {(page, counterpart(page)) if page.startswith("docs/source-en/") else (counterpart(page), page) for page in pages if counterpart(page)}
    for en_page, zh_page in sorted(pairs):
        assert en_page is not None and zh_page is not None
        mine, theirs = base / en_page, base / zh_page
        if not (mine.exists() and theirs.exists()):
            continue
        en, zh = toctree_entries(mine), toctree_entries(theirs)
        if not en != zh:
            continue
        only = "; ".join(f"only in {lang}: {', '.join(sorted(s))}" for lang, s in (("EN", en - zh), ("ZH", zh - en)) if s)
        findings.append(route.Finding("major", en_page, None, "docs/parity", f"toctrees differ ({only})"))
    return findings


def is_cjk(char: str) -> bool:
    return unicodedata.east_asian_width(char) in ("W", "F")


def check_hard_wrap(page: Path, rel: str) -> list[route.Finding]:
    """检查中文段落是否存在未转义的硬换行。"""
    findings: list[route.Finding] = []
    import check_rst_markup

    source = page.read_text(encoding="utf-8")
    for block in check_rst_markup.prose_blocks(source):
        rows = block.text.split("\n")
        if any(table_border.match(row) for row in rows):
            continue
        for previous, current, number in zip(rows, rows[1:], block.lines[1:]):
            prev_stripped = previous.rstrip()
            if not prev_stripped or prev_stripped.endswith("\\"):
                continue
            head = previous.lstrip()
            marker = list_marker.match(head)
            column = len(previous) - len(head) + (marker.end() if marker else 0)
            text = current[column:]
            if is_cjk(prev_stripped[-1]) and len(current) - len(current.lstrip()) == column and text and is_cjk(text[0]):
                findings.append(
                    route.Finding(
                        "minor",
                        rel,
                        number,
                        "docs/zh-hard-wrap",
                        "Chinese prose continues from the line above without '\\'; join the lines or escape the line break",
                    )
                )
    return findings


def check_page(page: Path, rel: str, known: set[str]) -> list[route.Finding]:
    """检查标记、代码符号、文档链接和中文换行。"""
    import check_rst_markup

    findings = [route.Finding("critical" if f.level == "ERROR" else "major", rel, f.line, "docs/markup", f.message) for f in check_rst_markup.check_file(page)]
    findings += [
        route.Finding(
            "major",
            rel,
            number,
            "docs/symbol",
            f"``{token}`` names nothing in the repository; rename, delete, or add it to ALLOWED in check_doc_symbols.py if it is illustrative",
        )
        for number, token in check_doc_symbols.literals(page)
        if rel.startswith(check_doc_symbols.DOC_ROOTS) and token not in known
    ]
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if not rtd_link.search(line):
            continue
        findings.append(route.Finding("major", rel, number, "docs/rtd-link", "hardcoded Read the Docs link to an HarnessVLA page; use :doc: or :ref:"))
    if rel.startswith("docs/source-zh/"):
        findings += check_hard_wrap(page, rel)
    return findings


def check_build() -> list[route.Finding]:
    explicit_venv = Path(os.environ["DOCS_VENV"]) if os.environ.get("DOCS_VENV") else None
    python = ensure_venv(explicit_venv or VENV, REQUIREMENTS, explicit=explicit_venv is not None)
    findings: list[route.Finding] = []
    with tempfile.TemporaryDirectory(prefix="harnessvla-docs-") as output:
        for lang in ("en", "zh"):
            source = route.REPO_ROOT / "docs" / f"source-{lang}"
            print(f"building {source.relative_to(route.REPO_ROOT)}", flush=True)
            for record in build(python, source, Path(output) / lang):
                head, *rest = record.splitlines()
                where = warning_at.match(head)
                path, line = f"docs/source-{lang}", None
                if where:
                    path = relative(where["path"])
                    line = int(where["line"]) if where["line"] else None
                    head = head[where.end() :]
                findings.append(route.Finding("critical", path, line, "docs/build", " ".join([head, *[r.strip() for r in rest]])[:300]))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = route.check_parser(__doc__.splitlines()[0])
    parser.add_argument("--no-build", action="store_true", help="skip the Sphinx build")
    command_line_options = parser.parse_args(argv)
    selection = route.select("docs", command_line_options)
    changes = selection.changes
    pages = [change.path for change in changes if change.status != "D" and change.path.endswith(".rst") and change.path.startswith("docs/")]
    findings = check_parity(changes) + check_toctrees(pages)
    if pages:
        ensure_docutils(argv)
        import check_writing

        known = (
            check_doc_symbols.vocabulary(route.REPO_ROOT) | check_doc_symbols.ALLOWED | check_doc_symbols.EXTERNAL | check_doc_symbols.KNOWN_DRIFT
            if any(p.startswith(check_doc_symbols.DOC_ROOTS) for p in pages)
            else set()
        )
        names = check_writing.code_names(route.REPO_ROOT)
        added = {change.path for change in changes if change.status == "A"}
        for page in pages:
            path = route.REPO_ROOT / page
            page_findings = check_page(path, page, known)
            page_findings += check_writing.check_page(path, page, names, page in added)
            findings += selection.relevant(page_findings)
    if command_line_options.no_build:
        print("skipped: the Sphinx build (--no-build)")
    elif any(change.path.startswith("docs/") for change in changes) and (route.REPO_ROOT / "docs").is_dir():
        findings += check_build()
    return route.report("docs", findings)


if __name__ == "__main__":
    raise SystemExit(main())
