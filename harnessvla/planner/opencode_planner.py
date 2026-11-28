# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为 OpenCode 配置模型与工具，复用 ACP 会话驱动。"""

from __future__ import annotations
import json
import os
import shutil
from collections.abc import Callable
from harnessvla.planner.utils.agent_protocol_session import AcpPlanner, AcpSession
from harnessvla.planner.utils.agent_runtime import agent_environment


class OpenCodePlanner(AcpPlanner):
    """使用已有提供商配置和机器人工具运行 OpenCode。"""

    backend = "opencode"
    label = "OpenCode"

    @staticmethod
    def create_secret_redactor() -> Callable[[str], str]:
        try:
            config = json.loads(os.environ.get("OPENCODE_CONFIG_CONTENT") or "{}")
        except json.JSONDecodeError:
            config = {}
        secrets = {}
        providers = config.get("provider") if isinstance(config, dict) else None
        if isinstance(providers, dict):
            for name, provider in providers.items():
                options = provider.get("options") if isinstance(provider, dict) else None
                key = options.get("apiKey") if isinstance(options, dict) else None
                if isinstance(key, str):
                    secrets[f"provider.{name}.options.apiKey"] = key
        return AcpPlanner.create_secret_redactor(secrets)

    def _create_session(self, root, control, emit, stderr_path, *, mcp_url, tool_names, redact) -> AcpSession:
        binary = os.environ.get("OPENCODE_BIN") or shutil.which("opencode")
        if not binary:
            raise FileNotFoundError("OpenCode is not installed; install it or set OPENCODE_BIN")
        environment = agent_environment()
        environment["OPENCODE_DISABLE_PROJECT_CONFIG"] = "1"
        environment["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"
        environment["OPENCODE_DISABLE_EXTERNAL_SKILLS"] = "1"
        config = json.loads(environment.get("OPENCODE_CONFIG_CONTENT") or "{}")
        config.update(
            default_agent=root.name,
            agent={root.name: {"mode": "primary", "permission": {"*": "deny", **{f"harnessvla_{name}": "allow" for name in tool_names}}}},
            autoupdate=False,
            share="disabled",
        )
        environment["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
        return AcpSession(
            command=[binary, "acp", "--pure"],
            cwd=root,
            env=environment,
            model=self._model,
            reasoning_effort=self._reasoning_effort,
            mcp_url=mcp_url,
            control=control,
            emit_event=emit,
            stderr_path=stderr_path,
            redact=redact,
        )
