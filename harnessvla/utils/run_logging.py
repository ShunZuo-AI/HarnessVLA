# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""统一日志格式、日志对象和每次运行的输出目录。"""

from __future__ import annotations
import logging
import sys
from pathlib import Path
from harnessvla.utils.project_paths_and_devices import get_repo_root

# All loggers we configure live under this namespace so third-party
# libraries (httpx, anthropic, urllib3, …) don't bleed into our output.
pkg_logger_name = "harnessvla"

_log_initialized = False
_output_dir: Path | None = None


class ColourFormatter(logging.Formatter):
    """只给日志级别标记着色，不修改共享记录。"""

    _COLOURS = {
        logging.DEBUG: "\033[90m",  # grey
        logging.INFO: "",
        logging.WARNING: "\033[93m",  # yellow
        logging.ERROR: "\033[91m",  # red
        logging.CRITICAL: "\033[95m",  # magenta
    }
    _LEVEL_LETTERS = {logging.DEBUG: "D", logging.INFO: "I", logging.WARNING: "W", logging.ERROR: "E", logging.CRITICAL: "C"}
    _RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        body = super().format(record)
        colour = self._COLOURS.get(record.levelno, "")
        letter = self._LEVEL_LETTERS.get(record.levelno, "?")
        marker = f"{colour}{letter}{self._RESET}" if colour else letter
        return f"{marker} {body}"


class CompactLevelFormatter(logging.Formatter):
    """将日志级别格式化为单个字母。"""

    _LEVEL_LETTERS = {logging.DEBUG: "D", logging.INFO: "I", logging.WARNING: "W", logging.ERROR: "E", logging.CRITICAL: "C"}

    def format(self, record: logging.LogRecord) -> str:
        original = record.levelname
        record.levelname = self._LEVEL_LETTERS.get(record.levelno, original[:1])
        try:
            return super().format(record)
        finally:
            record.levelname = original


class StripPackagePrefixFilter(logging.Filter):
    """显示日志名称时移除 harnessvla 前缀。"""

    _PREFIX = pkg_logger_name + "."

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name == pkg_logger_name:
            record.name = "root"
        elif record.name.startswith(self._PREFIX):
            record.name = record.name[len(self._PREFIX) :]
        return True


def init_output_dir(log_dir: str | Path | None = None, verbose: bool = False) -> Path:
    """创建输出目录并初始化日志配置。"""
    global _log_initialized, _output_dir

    if log_dir is None:
        log_dir = get_repo_root() / "logs"
    _output_dir = Path(log_dir)
    if not _log_initialized and _output_dir.exists() and any(_output_dir.iterdir()):
        print(f"Warning: HarnessVLA output directory is not empty: {_output_dir}; existing files may be overwritten!", file=sys.stderr, flush=True)
    _output_dir.mkdir(parents=True, exist_ok=True)

    if _log_initialized:
        return _output_dir

    level = logging.DEBUG if verbose else logging.INFO

    package_logger = logging.getLogger(pkg_logger_name)
    package_logger.setLevel(level)
    package_logger.propagate = False
    package_logger.handlers.clear()

    strip_filter = StripPackagePrefixFilter()

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(level)
    stdout_handler.setFormatter(ColourFormatter("[%(name)s] %(message)s"))
    stdout_handler.addFilter(strip_filter)
    package_logger.addHandler(stdout_handler)

    file_handler = logging.FileHandler(str(_output_dir / "run.log"), encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(CompactLevelFormatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    file_handler.addFilter(strip_filter)
    package_logger.addHandler(file_handler)

    _log_initialized = True
    return _output_dir


def get_output_dir() -> Path:
    """返回最近一次初始化的输出目录。"""
    assert _output_dir is not None, "init_output_dir must be called before get_output_dir"
    return _output_dir


def get_logger(name: str = "") -> logging.Logger:
    """返回 harnessvla 命名空间下的日志器。"""
    if name:
        return logging.getLogger(f"{pkg_logger_name}.{name}")
    return logging.getLogger(pkg_logger_name)
