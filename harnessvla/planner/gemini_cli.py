# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为 Gemini CLI 配置命令、工作目录和凭证，复用 ACP 会话驱动。"""

from __future__ import annotations
import json
import os
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from harnessvla.planner.utils.agent_protocol_session import AcpPlanner, AcpSession
from harnessvla.planner.utils.agent_runtime import agent_environment

mcp_tool_prefix = "mcp_harnessvla_"
secret_env_names = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
# Gemini CLI treats an empty tools.core list as unset.
no_builtin_tools = ("__harnessvla_no_builtin_tools__",)


# Public backend


class GeminiCliPlanner(AcpPlanner):
    """配置 Gemini CLI 并复用 ACP 会话执行。"""

    backend = "gemini_cli"
    label = "Gemini CLI"

    def _create_session(self, root, control, emit, stderr_path, *, mcp_url, tool_names, redact) -> AcpSession:
        write_settings(root, tool_names=tool_names, reasoning_effort=self._reasoning_effort)
        cli_executable = os.environ.get("GEMINI_BIN") or shutil.which("gemini")
        if not cli_executable:
            raise FileNotFoundError("Gemini CLI is not installed; install @google/gemini-cli or set GEMINI_BIN")
        command = [cli_executable, "--acp", "--allowed-mcp-server-names", "harnessvla", "--extensions", "none"]
        if self._model:
            command.extend(["--model", self._model])
        return AcpSession(
            command=command,
            cwd=root,
            mcp_url=mcp_url,
            model=None,
            env={
                **agent_environment(),
                "GEMINI_CLI_NO_RELAUNCH": "1",
                # Trust the generated workspace so Gemini loads its local settings.
                "GEMINI_CLI_TRUST_WORKSPACE": "true",
                "NO_COLOR": "1",
            },
            control=control,
            emit_event=emit,
            stderr_path=stderr_path,
            redact=redact,
        )

    @staticmethod
    def create_secret_redactor() -> Callable[[str], str]:
        """保存会话凭证快照，用于事件和错误日志脱敏。"""
        secrets = {name: os.environ.get(name) for name in secret_env_names}
        path = Path.home() / ".gemini" / ".env"
        try:
            lines = path.read_text().splitlines()
        except OSError:
            lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            name = key.strip().removeprefix("export ").strip()
            if name not in secrets or secrets[name]:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            secrets[name] = value

        def redact(text: str) -> str:
            for name, secret in secrets.items():
                if secret and len(secret) >= 8:
                    text = text.replace(secret, f"<{name}>")
            return text

        return redact


# CLI configuration


def write_settings(root: Path, *, tool_names: Iterable[str] = (), reasoning_effort: str = "none") -> Path:
    """仅写入工作区配置，不修改用户 Gemini 配置。"""
    allowed_tools = [f"{mcp_tool_prefix}{name}" for name in tool_names]
    settings: dict[str, Any] = {
        "context": {"fileName": "HARNESSVLA_NO_PROJECT_CONTEXT.md", "includeDirectoryTree": False, "memoryBoundaryMarkers": []},
        "hooksConfig": {"enabled": False},
        "model": {"maxSessionTurns": -1},
        "privacy": {"usageStatisticsEnabled": False},
        "skills": {"enabled": False},
        "tools": {"core": allowed_tools or list(no_builtin_tools)},
    }
    if reasoning_effort != "none":
        if reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError("Gemini CLI supports --reasoning-effort none, low, medium, or high")
        settings["modelConfigs"] = {
            "overrides": [
                {
                    "match": {"isChatModel": True},
                    "modelConfig": {"generateContentConfig": {"thinkingConfig": {"thinkingLevel": reasoning_effort.upper(), "thinkingBudget": None}}},
                }
            ]
        }
    settings_dir = root / ".gemini"
    settings_dir.mkdir(parents=True, exist_ok=True)
    path = settings_dir / "settings.json"
    path.write_text(json.dumps(settings, indent=2) + "\n")
    return path
