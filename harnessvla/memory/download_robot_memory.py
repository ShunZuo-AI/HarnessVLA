# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""解析远端记忆来源，下载并生成独立本地副本。"""

from __future__ import annotations
import fcntl
import hashlib
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
import huggingface_hub
from harnessvla.utils.project_paths_and_devices import get_memory_dir


@dataclass(frozen=True)
class CorpusSnapshot:
    """记录下载快照及其中选定的语料目录。"""

    snapshot_directory: Path
    corpus_directory: Path


def parse_dataset_reference(value: str) -> tuple[str, str]:
    """解析数据集名称及版本，未指定版本时使用 main。"""
    repository, separator, revision = extract_dataset_reference(value).partition("@")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or any(part in (".", "..") for part in repository.split("/")):
        raise ValueError("expected owner/repo or a Hugging Face dataset URL with optional @revision")
    if separator and (not revision.strip() or revision != revision.strip()):
        raise ValueError("memory revision must not be empty or contain surrounding whitespace")
    return repository, revision if separator else "main"


def extract_dataset_reference(source: str) -> str:
    """从数据集地址提取仓库引用，普通仓库名原样返回。"""
    if not source.startswith("https://"):
        return source
    address = urlsplit(source)
    if address.netloc != "huggingface.co" or address.query or address.fragment:
        raise ValueError("memory repository must be a Hugging Face dataset URL")
    if not address.path.startswith("/datasets/"):
        raise ValueError("memory repository URL must start with /datasets/")
    return address.path.removeprefix("/datasets/")


def build_corpus_subpath(robot: str, version: str | None) -> str:
    """校验记忆版本并返回机器人语料目录。"""
    if version is None:
        return robot
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", version) or version in (".", ".."):
        raise ValueError("memory version must be a single corpus directory name")
    return f"{robot}/{version}"


def download_corpus_snapshot(repository: str, revision: str, prefix: str) -> CorpusSnapshot:
    """下载指定语料并确认目录非空。"""
    snapshot = Path(huggingface_hub.snapshot_download(repo_id=repository, repo_type="dataset", revision=revision, allow_patterns=[f"{prefix}/**"]))
    corpus = snapshot / prefix
    if not corpus.is_dir() or not any(corpus.rglob("*")):
        raise ValueError(f"Memory source has no {prefix}/ corpus")
    return CorpusSnapshot(snapshot, corpus)


def copy_corpus_if_missing(source: Path, destination: Path, lock_path: Path) -> Path:
    """加锁复用或原子创建语料副本，复制时展开符号链接。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if destination.exists():
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary_directory:
            staged_corpus = Path(temporary_directory) / "corpus"
            shutil.copytree(source, staged_corpus, symlinks=False)
            staged_corpus.replace(destination)
    return destination


def cache_downloaded_corpus(corpus: CorpusSnapshot, repository: str, robot: str, *, version: str | None, cache_dir: Path | None) -> Path:
    """按仓库、提交和语料版本隔离本地缓存。"""
    repository_key = hashlib.sha256(repository.encode()).hexdigest()[:20]
    repository_cache = (cache_dir or get_memory_dir(robot) / ".sources") / repository_key
    relative_path = Path("versioned") / robot / version if version else Path(robot)
    destination = repository_cache / corpus.snapshot_directory.name / relative_path
    return copy_corpus_if_missing(corpus.corpus_directory, destination, repository_cache / "sync.lock")


def cache_robot_memory_dataset(source: str, robot: str, *, version: str | None = None, cache_dir: Path | None = None) -> Path:
    """下载指定机器人记忆并返回独立缓存目录。"""
    prefix = build_corpus_subpath(robot, version)
    repository, revision = parse_dataset_reference(source)
    downloaded_corpus = download_corpus_snapshot(repository, revision, prefix)
    return cache_downloaded_corpus(downloaded_corpus, repository, robot, version=version, cache_dir=cache_dir)
