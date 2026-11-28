# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，选择、下载或组织该机器人的任务与通用经验库。"""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
import huggingface_hub
from harnessvla.environment_runtime.robot_spec import RunConfig
from harnessvla.memory.download_robot_memory import parse_dataset_reference
from harnessvla.memory.select_memory_version import select_model_version
from harnessvla.utils.project_paths_and_devices import get_memory_dir
from harnessvla.utils.run_logging import get_logger

logger = get_logger("memory")
GPT5 = "GPT_5.5_xhigh"
ASTRA = "GPT_6_astra_low"
memory_versions = ("auto", GPT5, ASTRA)
DEFAULT_REPO = "RLinf/RPent-memory"


def validate_options(args: argparse.Namespace) -> None:
    """校验记忆配置，不启动服务或下载文件。"""
    if getattr(args, "memory_version", "auto") != "auto" and (getattr(args, "explore", False) or getattr(args, "memory_profile", None) == "local"):
        raise ValueError("--memory-version requires --memory-profile hf; local memory and exploration use --memory-dir")
    if getattr(args, "planner", None) == "flash" and getattr(args, "memory_version", "auto") == ASTRA:
        raise ValueError(f"{ASTRA} has no Flash/Task Card replay assets; choose {GPT5}")


def prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    """任务开始前绑定选定记忆库。"""
    validate_options(args)
    profile = getattr(args, "memory_profile", None) or ("local" if getattr(args, "explore", False) else "hf")
    if profile == "local":
        return
    version = select_version(getattr(args, "memory_version", "auto"), model=args.model, planner=args.planner)
    repo, revision = parse_dataset_reference(args.memory_repo) if args.memory_repo else (None, "main")
    root = sync_version(version=version, revision=revision, repo_id=repo, cache_dir=get_memory_dir("libero") / ".versions")
    if args.planner == "flash":
        replay_directory(root)
    config.prompt_vars["memory_dir"] = root
    config.prompt_vars["memory_version"] = version


def select_version(version: str = "auto", *, model: str | None = None, planner: str = "api") -> str:
    """切换记忆库，不改变运行模型或推理强度。"""
    if version not in memory_versions:
        raise ValueError(f"Unknown memory version: {version!r}")
    if version != "auto":
        return version
    if planner == "flash":
        return GPT5
    return select_model_version(version, model=model, planner=planner, model_versions={"gpt-5.5": GPT5, "gpt-6-astra": ASTRA}, default_version=GPT5)


def replay_directory(root: Path) -> Path:
    """查找生成的 Flash 计划或已发布回放资源。"""
    for name in ("flash", "task_card"):
        directory = root / name
        if directory.is_dir() and any(directory.glob("*_plan.json")):
            return directory
    raise ValueError(f"Memory {root} has no Flash/Task Card replay assets. Select --memory-version {GPT5} or provide a local replay corpus.")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_relative(name: str) -> bool:
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and name == path.as_posix()


def matches_files(root: Path, files: dict[str, str]) -> bool:
    try:
        actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() or path.is_symlink()}
        return bool(files) and actual == set(files) and all(safe_relative(name) and file_sha256(root / name) == digest for name, digest in files.items())
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return False


def cached_files_match_receipt(root: Path) -> bool:
    try:
        receipt = json.loads((root.parent / f"{root.name}.receipt.json").read_text())
        return receipt.get("prefix") == f"libero/{root.name}/" and matches_files(root, receipt["files"])
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return False


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def is_commit(value: str) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(character in "0123456789abcdefABCDEF" for character in value)


class VersionedMemory:
    """同步一个版本的记忆，隔离仓库、提交与离线缓存。"""

    def __init__(self, version: str, cache_dir: Path, repo_id: str | None, revision: str) -> None:
        if version not in (GPT5, ASTRA):
            raise ValueError("sync_version requires a resolved memory version")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("memory revision cannot be empty")
        self.version = version
        self.revision = revision
        self.pinned_commit = revision.lower() if is_commit(revision) else None
        self.repository = repo_id or os.environ.get("HARNESSVLA_MEMORY_HF_REPO", DEFAULT_REPO)
        repository_key = hashlib.sha256(self.repository.encode()).hexdigest()[:20]
        self.cache = Path(cache_dir).resolve() / repository_key
        reference_key = hashlib.sha256(f"{revision}:{version}".encode()).hexdigest()
        self.reference_file = self.cache / f"{reference_key}.json"

    def sync(self, output_dir: Path | None) -> Path:
        """加锁同步和校验缓存，可导出到独立目录。"""
        self.cache.mkdir(parents=True, exist_ok=True)
        with (self.cache / "sync.lock").open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            root = self.resolve_corpus()
            if output_dir is not None:
                receipt = json.loads((root.parent / f"{self.version}.receipt.json").read_text())
        logger.info("memory: %s @ %s, root=%s", self.version, self.commit, root)
        if output_dir is None:
            return root
        return self.export_corpus(root, Path(output_dir).resolve(), receipt["files"])

    def resolve_corpus(self) -> Path:
        """优先解析远端版本，无法连接时只使用对应的已验证缓存。"""
        try:
            if os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "YES", "TRUE", "ON"):
                raise ConnectionError("HF_HUB_OFFLINE")
            repository_info = huggingface_hub.HfApi().repo_info(self.repository, repo_type="dataset", revision=self.pinned_commit or self.revision)
        except Exception as exception:
            root = self.read_verified_cache()
            logger.warning("Memory Hub unavailable (%s); using verified %s", type(exception).__name__, root)
            return root
        self.commit = repository_info.sha
        if not is_commit(self.commit) or (self.pinned_commit is not None and self.commit.lower() != self.pinned_commit):
            raise ValueError("Hub response does not match the requested memory commit")
        self.commit = self.commit.lower()
        root = self.cache / "snapshots" / self.commit / self.version
        if not cached_files_match_receipt(root):
            self.download_corpus(repository_info, root)
        write_json(self.reference_file, {"commit": self.commit, "version": self.version, "repo": self.repository})
        return root

    def read_verified_cache(self) -> Path:
        """读取请求版本对应的完整缓存，拒绝跨仓库或跨提交回退。"""
        try:
            if self.pinned_commit is not None:
                self.commit = self.pinned_commit
            else:
                reference = json.loads(self.reference_file.read_text())
                if reference.get("repo") != self.repository or reference.get("version") != self.version:
                    raise ValueError("cache pointer identity mismatch")
                self.commit = reference["commit"]
            if not is_commit(self.commit):
                raise ValueError("invalid cached commit")
            self.commit = self.commit.lower()
            root = self.cache / "snapshots" / self.commit / self.version
            if not cached_files_match_receipt(root):
                raise ValueError("incomplete or modified cache")
            return root
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exception:
            raise RuntimeError(f"Cannot resolve {self.repository}@{self.revision}: no complete cache for {self.version}") from exception

    def download_corpus(self, repository_info, root: Path) -> None:
        """核对远端清单和文件校验和，原子安装语料。"""
        prefix = f"libero/{self.version}/"
        selected_files = [entry.rfilename for entry in repository_info.siblings if entry.rfilename.startswith(prefix)]
        if not selected_files:
            raise ValueError(
                f"{self.repository}@{self.commit} has no versioned {self.version} corpus. "
                "Download the current versioned dataset; historical unversioned layouts require the matching historical client."
            )
        manifest_path = huggingface_hub.hf_hub_download(self.repository, "libero/manifest.json", repo_type="dataset", revision=self.commit)
        manifest = json.loads(Path(manifest_path).read_text())
        expected_hashes = manifest["versions"][self.version]["files"]
        relative_files = [name.removeprefix(prefix) for name in selected_files]
        self.validate_file_list(relative_files, expected_hashes)
        snapshot = Path(huggingface_hub.snapshot_download(self.repository, repo_type="dataset", revision=self.commit, allow_patterns=selected_files))
        self.install_corpus(snapshot / prefix, root, relative_files, expected_hashes)

    @staticmethod
    def validate_file_list(relative_files: list[str], expected_hashes: dict[str, str]) -> None:
        """检查路径安全、清单一致性和索引文件。"""
        if any(not safe_relative(name) for name in relative_files):
            raise ValueError("Unsafe memory file path")
        if set(relative_files) != set(expected_hashes):
            raise ValueError("Memory manifest does not match the selected file list")
        if "MEMORY.md" not in relative_files:
            raise ValueError("Memory corpus is missing MEMORY.md")

    def install_corpus(self, source: Path, root: Path, filenames: list[str], expected_hashes: dict[str, str]) -> None:
        """在临时目录校验全部文件，再替换缓存并写入凭据。"""
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as temporary_directory:
            corpus = Path(temporary_directory) / self.version
            hashes = {}
            for filename in filenames:
                destination = corpus / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / filename, destination)
                hashes[filename] = file_sha256(destination)
            if hashes != expected_hashes:
                raise ValueError("Memory file checksum mismatch")
            if root.exists():
                shutil.rmtree(root)
            corpus.replace(root)
            write_json(root.parent / f"{self.version}.receipt.json", {"prefix": f"libero/{self.version}/", "files": hashes})

    @staticmethod
    def export_corpus(root: Path, destination: Path, hashes: dict[str, str]) -> Path:
        """校验并导出语料，禁止覆盖已有目录。"""
        if destination == root:
            return destination
        if destination.exists():
            raise ValueError(f"Output directory already exists: {destination}; choose a new directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary_directory:
            corpus = Path(temporary_directory) / "corpus"
            shutil.copytree(root, corpus)
            if not matches_files(corpus, hashes):
                raise ValueError("Memory contents changed during export")
            corpus.replace(destination)
        return destination


def sync_version(*, version: str, cache_dir: Path, repo_id: str | None = None, revision: str = "main", output_dir: Path | None = None) -> Path:
    """下载完整记忆库，断网时仅复用已验证缓存。"""
    return VersionedMemory(version, cache_dir, repo_id, revision).sync(output_dir)


def main(argv: list[str] | None = None) -> int:
    """下载 LIBERO 记忆库，不启动机器人服务。"""
    argument_parser = argparse.ArgumentParser(prog="python -m environments.simulation.libero.robot_tasks.prepare_task_memory")
    commands = argument_parser.add_subparsers(dest="command", required=True)
    sync = commands.add_parser("sync", help="Download one model-specific LIBERO corpus.")
    sync.add_argument("--memory-version", choices=memory_versions, default="auto")
    sync.add_argument("--model", default=None)
    sync.add_argument(
        "--planner",
        choices=["api", "codex", "claude_code", "flash"],
        default="api",
        help="Planner backend (default: api); codex uses CODEX_MODEL when --model is omitted.",
    )
    sync.add_argument("--revision", default="main", help="Hub commit, tag or branch.")
    sync.add_argument("--output-dir", type=Path, help="Copy into a new local corpus directory.")
    command_line_options = argument_parser.parse_args(argv)
    version = select_version(command_line_options.memory_version, model=command_line_options.model, planner=command_line_options.planner)
    root = sync_version(
        version=version, revision=command_line_options.revision, cache_dir=get_memory_dir("libero") / ".versions", output_dir=command_line_options.output_dir
    )
    print(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
