# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""管理外部 Agent 的子进程环境、日志和运行产物。"""

from __future__ import annotations
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, TextIO
from harnessvla.planner.planner_interface import PlannerResult
from harnessvla.utils.run_logging import get_logger

logger = get_logger("agent_runtime")


def agent_environment() -> dict[str, str]:
    """沿用环境变量，本地 MCP 流量绕过代理。"""
    environment = dict(os.environ)
    entries = [item.strip() for key in ("NO_PROXY", "no_proxy") for item in environment.get(key, "").split(",") if item.strip()]
    bypass = ",".join(dict.fromkeys([*entries, "127.0.0.1", "localhost"]))
    environment["NO_PROXY"] = environment["no_proxy"] = bypass
    return environment


class AgentArtifacts:
    """管理对话记录路径、耗时和通用规划结果。"""

    def __init__(self, backend: str, output_path: Path | None, *, directory: Path | None = None) -> None:
        """分配输出路径，保留后端临时目录语义。"""
        self.backend = backend
        if output_path is None:
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(suffix=".out", prefix=f"{backend}_task_", dir=directory, delete=False) as file_obj:
                output_path = Path(file_obj.name)
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = output_path
        self.raw_stream_path = self.sidecar(".stream.jsonl")
        self.started = time.monotonic()
        # The session runner records why planning ended when it is not an error
        # the caller can infer, such as reaching the time budget.
        self.stop_reason: str | None = None

    def sidecar(self, suffix: str) -> Path:
        """返回伴随产物路径，不替换输出文件后缀。"""
        return self.output_path.with_suffix(self.output_path.suffix + suffix)

    def result(
        self, *, finish_result: dict[str, Any] | None, final_response: str | None, stats: dict[str, Any], error: str | None, **extra_paths: Path
    ) -> PlannerResult:
        """汇总运行结果、后端统计和产物路径。"""
        text = self.output_path.read_text(errors="replace")
        logger.info("%s output: %s", self.backend, self.output_path)
        logger.info("%s raw stream: %s", self.backend, self.raw_stream_path)
        return PlannerResult(
            finish_result=finish_result,
            messages=[{"role": self.backend, "content": text}],
            stats={
                "backend": self.backend,
                "elapsed_s": round(time.monotonic() - self.started, 1),
                "output_chars": len(text),
                "output_path": str(self.output_path),
                "raw_stream_path": str(self.raw_stream_path),
                "last_message_chars": len(final_response or ""),
                **{name: str(path) for name, path in extra_paths.items()},
                **stats,
            },
            error=error,
            stop_reason="finish" if finish_result is not None else self.stop_reason,
        )


def write_jsonl(stream: TextIO, value: Any) -> None:
    """写入并刷新单条 JSON 事件。"""
    stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
    stream.flush()


def short_json(value: Any, *, limit: int = 1000) -> str:
    """生成限长的对话记录 JSON 预览。"""
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + f"...(+{len(text) - limit})"
