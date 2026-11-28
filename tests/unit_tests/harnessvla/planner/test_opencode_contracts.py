# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证OpenCode 规划器适配。"""

import json
import pytest
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.planner.check_model_connection import LlmCheckRequest, check_llm
from harnessvla.planner.opencode_planner import OpenCodePlanner
from harnessvla.planner.planner_interface import build_planner
from harnessvla.planner.utils.agent_protocol_session import AcpSession


@pytest.mark.parametrize(
    ("config", "detail"), [("{bad", "JSONDecodeError"), ("null", "AttributeError"), ('{"provider": null}', "Invalid provider configuration")]
)
def test_check_reports_invalid_inline_config(monkeypatch, config, detail):
    monkeypatch.setenv("OPENCODE_BIN", "/configured/opencode")
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", config)

    async def reject_config(self, prompt):
        raise RuntimeError("Invalid provider configuration")

    monkeypatch.setattr(AcpSession, "run", reject_config)
    result = check_llm(LlmCheckRequest(planner="opencode"))
    assert result.status == "sdk_error"
    assert detail in result.detail


@pytest.mark.parametrize("probe", [False, True])
def test_opencode_preserves_provider_and_scopes_tools(tmp_path, monkeypatch, probe):
    monkeypatch.setenv("OPENCODE_BIN", "/configured/opencode")
    monkeypatch.setenv("OPENCODE_DISABLE_EXTERNAL_SKILLS", "0")
    original = json.dumps({"provider": {"local": {"options": {"baseURL": "https://example.invalid"}}}})
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", original)
    planner = build_planner(
        "opencode", output_dir=tmp_path, recipe_tag="test", robot_name="libero", model="local/exact-model", dashboard_events=NullDashboardEventSink()
    )
    session = planner._create_session(
        tmp_path,
        None,
        lambda event: None,
        tmp_path / "stderr.log",
        mcp_url=None if probe else "http://127.0.0.1:1234/mcp/",
        tool_names=() if probe else ("observe", "finish"),
        redact=planner.create_secret_redactor(),
    )
    session_config = json.loads(session._env["OPENCODE_CONFIG_CONTENT"])
    assert session_config["provider"] == json.loads(original)["provider"]
    assert session_config["share"] == "disabled" and session_config["autoupdate"] is False
    agent = session_config["agent"][session_config["default_agent"]]
    assert "steps" not in agent
    assert agent["permission"] == ({"*": "deny"} if probe else {"*": "deny", "harnessvla_observe": "allow", "harnessvla_finish": "allow"})
    assert session._command == ["/configured/opencode", "acp", "--pure"]
    assert session._model == "local/exact-model"
    assert session._env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
    assert session._env["OPENCODE_DISABLE_CLAUDE_CODE"] == "1"
    assert session._env["OPENCODE_DISABLE_EXTERNAL_SKILLS"] == "1"
    assert "127.0.0.1" in session._env["NO_PROXY"]
    assert not list(tmp_path.iterdir())


def test_missing_opencode_is_reported_without_guessing_credentials(monkeypatch):
    monkeypatch.delenv("OPENCODE_BIN", raising=False)
    monkeypatch.setattr("harnessvla.planner.opencode_planner.shutil.which", lambda name: None)
    result = check_llm(LlmCheckRequest(planner="opencode"))
    assert result.status == "sdk_error"
    assert "OPENCODE_BIN" in result.detail
    assert result.credential_present is None


def test_redaction_snapshots_environment_and_inline_provider_keys(monkeypatch):
    env_key = "opencode-env-secret"
    inline_key = "opencode-inline-secret"
    monkeypatch.setenv("TEST_API_KEY", env_key)
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps({"provider": {"local": {"options": {"apiKey": inline_key}}}}))
    redact = OpenCodePlanner.create_secret_redactor()
    monkeypatch.setenv("TEST_API_KEY", "replacement-env-secret")
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT")
    detail = redact(f"Request failed: {env_key} {inline_key}")
    assert detail == "Request failed: <TEST_API_KEY> <provider.local.options.apiKey>"
    assert redact("replacement-env-secret") == "replacement-env-secret"


def test_check_redacts_inline_provider_key(monkeypatch):
    secret = "opencode-inline-secret"
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps({"provider": {"local": {"options": {"apiKey": secret}}}}))

    def fail(self, prompt):
        raise RuntimeError(f"API key rejected: {secret}")

    monkeypatch.setattr(OpenCodePlanner, "probe", fail)
    result = check_llm(LlmCheckRequest(planner="opencode"))
    assert result.status == "auth_failed"
    assert "<provider.local.options.apiKey>" in result.detail
    assert secret not in result.detail
