# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证规划器连接检查。"""

from __future__ import annotations
import asyncio
from types import SimpleNamespace
from typing import Any
import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from harnessvla.planner import check_model_connection as check_mod
from harnessvla.planner.check_model_connection import (
    LlmCheckRequest,
    check_llm,
    check_statuses,
    cli_login_timeout_s,
    default_timeout_s,
    probe_prompt,
    status_auth_failed,
    status_invalid_model,
    status_missing_api_key,
    status_missing_config,
    status_network_error,
    status_ok,
    status_provider_error,
    status_sdk_error,
    status_unsupported_provider,
)

sentinel_key = "sk-sentinel-must-never-be-echoed"


@pytest.fixture(autouse=True)
def clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离开发者真实凭证。"""
    for name in (
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "ANTHROPIC_BASE_URL",
        "GEMINI_BASE_URL",
        "OPENAI_BASE_URL",
        "CODEX_BASE_URL",
        "CODEX_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_cli_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离真实 CLI 登录，保证无凭证测试可复现。"""
    monkeypatch.setattr(check_mod, "has_cli_login", lambda planner: False)


def reply_model(text: str = "ok") -> FunctionModel:
    """返回固定文本回复的模型。"""

    def respond(messages: Any, info: Any) -> ModelResponse:
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(respond)


def raising_model(exc: Exception) -> FunctionModel:
    """返回请求时抛出指定异常的模型。"""

    def respond(messages: Any, info: Any) -> ModelResponse:
        raise exc

    return FunctionModel(respond)


def patch_model(monkeypatch: pytest.MonkeyPatch, model: Any) -> None:
    """替换模型构造入口，不连接提供商。"""
    monkeypatch.setattr("harnessvla.planner.planner_interface.build_api_model", lambda model_id, base_url=None: model)


# Contract surface


def test_every_status_is_declared_in_the_public_tuple() -> None:
    assert set(check_statuses) == {
        status_ok,
        status_missing_config,
        status_unsupported_provider,
        status_missing_api_key,
        status_auth_failed,
        status_invalid_model,
        status_network_error,
        status_provider_error,
        status_sdk_error,
    }


def test_diagnostic_timeouts_never_inherit_the_run_default() -> None:
    assert default_timeout_s == {"api": 30, "claude_code": 90, "codex": 90, "gemini_cli": 90, "opencode": 90}
    for planner, expected in default_timeout_s.items():
        assert LlmCheckRequest(planner=planner).resolved_timeout_s() == expected
    assert LlmCheckRequest(planner="api", timeout_s=5).resolved_timeout_s() == 5


def test_unknown_planner_is_rejected_without_touching_a_backend() -> None:
    result = check_llm(LlmCheckRequest(planner="telepathy", model="x:y"))

    assert result.ok is False
    assert result.status == status_missing_config
    assert "telepathy" in result.detail


def test_check_refuses_to_run_inside_an_active_event_loop() -> None:
    async def call_from_loop() -> Any:
        return check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    result = asyncio.run(call_from_loop())

    assert result.ok is False
    assert result.status == status_sdk_error
    assert "event loop" in result.detail


def test_check_never_raises_even_when_the_backend_explodes(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(request: Any) -> Any:
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(check_mod, "check_api", boom)
    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.ok is False
    assert result.status == status_sdk_error
    assert "backend exploded" in result.detail


# api planner: configuration failures, detected before any request


def test_api_without_a_model_reports_missing_config() -> None:
    result = check_llm(LlmCheckRequest(planner="api"))

    assert result.status == status_missing_config
    assert "provider prefix" in result.detail


def test_api_model_without_a_provider_prefix_reports_missing_config() -> None:
    result = check_llm(LlmCheckRequest(planner="api", model="gpt-5.5"))

    assert result.status == status_missing_config
    assert "gpt-5.5" in result.detail


def test_api_unknown_provider_prefix_reports_unsupported_provider() -> None:
    result = check_llm(LlmCheckRequest(planner="api", model="nosuchprovider:m"))

    assert result.status == status_unsupported_provider
    assert result.ok is False


@pytest.mark.parametrize(
    ("model", "env_var"),
    [
        ("anthropic:claude-opus-4-8", "ANTHROPIC_API_KEY"),
        ("google:test-model", "GEMINI_API_KEY"),
        ("openai:gpt-5.5", "OPENAI_API_KEY"),
        ("openai-chat:glm-5.2", "OPENAI_API_KEY"),
    ],
)
def test_api_missing_key_names_the_variable_for_each_documented_provider(model: str, env_var: str) -> None:
    result = check_llm(LlmCheckRequest(planner="api", model=model))

    assert result.status == status_missing_api_key
    assert result.credential_env == env_var
    assert result.credential_present is False
    assert env_var in result.detail


def test_api_empty_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == status_missing_api_key


@pytest.mark.parametrize(
    ("google_key", "gemini_key", "expected_env"),
    [
        (None, sentinel_key, "GEMINI_API_KEY"),
        (sentinel_key, None, "GOOGLE_API_KEY"),
        (sentinel_key, "fallback-key", "GOOGLE_API_KEY"),
        ("", sentinel_key, "GEMINI_API_KEY"),
    ],
)
def test_api_google_credentials_match_sdk_precedence(
    monkeypatch: pytest.MonkeyPatch, google_key: str | None, gemini_key: str | None, expected_env: str
) -> None:
    async def reply(agent_cls, settings_cls, model) -> str:
        assert model.client._api_client.api_key == sentinel_key
        await model.client.aio.aclose()
        model.client.close()
        return "ok"

    for name, value in (("GOOGLE_API_KEY", google_key), ("GEMINI_API_KEY", gemini_key)):
        if value is not None:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(check_mod, "run_api_probe", reply)

    result = check_llm(LlmCheckRequest(planner="api", model="google:gemini"))

    assert result.status == status_ok
    assert result.credential_env == expected_env
    assert result.credential_present is True
    assert result.base_url_env == "GEMINI_BASE_URL"


# api planner: request outcomes


def test_api_success_reports_reply_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)
    patch_model(monkeypatch, reply_model("ok"))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.ok is True
    assert result.status == status_ok
    assert result.reply == "ok"
    assert result.latency_s is not None and result.latency_s >= 0
    assert result.credential_present is True


def test_api_empty_reply_is_a_provider_error_not_a_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)
    patch_model(monkeypatch, reply_model("   "))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.ok is False
    assert result.status == status_provider_error


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (400, status_invalid_model),
        (401, status_auth_failed),
        (403, status_auth_failed),
        (404, status_provider_error),
        (429, status_provider_error),
        (500, status_provider_error),
        (503, status_provider_error),
    ],
)
def test_api_http_errors_split_auth_from_provider_failures(monkeypatch: pytest.MonkeyPatch, status_code: int, expected: str) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)
    patch_model(monkeypatch, raising_model(ModelHTTPError(status_code=status_code, model_name="m", body="denied")))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == expected
    assert "denied" in result.detail


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("connection refused"),
        httpx.ConnectTimeout("connect timed out"),
        httpx.ReadTimeout("read timed out"),
        httpx.ProxyError("proxy refused"),
    ],
)
def test_api_transport_failures_report_network_error(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)
    patch_model(monkeypatch, raising_model(exc))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == status_network_error


def test_api_timeout_reports_network_error_and_names_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)

    async def never_finishes(*args: Any, **kwargs: Any) -> str:
        await asyncio.sleep(30)
        return "unreachable"

    patch_model(monkeypatch, reply_model("ok"))
    monkeypatch.setattr(check_mod, "run_api_probe", never_finishes)

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m", timeout_s=1))

    assert result.status == status_network_error
    assert "1s" in result.detail


def test_api_user_error_during_resolution_is_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)

    def raise_user_error(model_id: str, base_url: str | None = None) -> Any:
        raise UserError("Unknown model: anthropic:m")

    monkeypatch.setattr("harnessvla.planner.planner_interface.build_api_model", raise_user_error)
    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == status_unsupported_provider


@pytest.mark.parametrize(("provider", "key_env"), [("anthropic", "ANTHROPIC_API_KEY"), ("google", "GEMINI_API_KEY")])
def test_api_base_url_override_is_forwarded_and_reported(monkeypatch: pytest.MonkeyPatch, provider: str, key_env: str) -> None:
    monkeypatch.setenv(key_env, sentinel_key)
    seen: dict[str, Any] = {}

    def capture(model_id: str, base_url: str | None = None) -> Any:
        seen["model"] = model_id
        seen["base_url"] = base_url
        return reply_model("ok")

    monkeypatch.setattr("harnessvla.planner.planner_interface.build_api_model", capture)
    result = check_llm(LlmCheckRequest(planner="api", model=f"{provider}:m", base_url="https://gateway.example"))

    assert seen == {"model": f"{provider}:m", "base_url": "https://gateway.example"}
    assert result.base_url == "https://gateway.example"
    assert result.ok is True


# Secret hygiene


@pytest.mark.parametrize("scenario", ["success", "auth_failed", "network_error"])
def test_the_api_key_value_never_reaches_the_result(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)
    models = {
        "success": reply_model("ok"),
        "auth_failed": raising_model(ModelHTTPError(status_code=401, model_name="m", body="bad key")),
        "network_error": raising_model(httpx.ConnectError("refused")),
    }
    patch_model(monkeypatch, models[scenario])

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert sentinel_key not in repr(result)
    assert sentinel_key not in str(result.as_dict())
    assert result.credential_env == "ANTHROPIC_API_KEY"


def test_a_provider_error_body_echoing_the_key_is_not_carried_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)
    patch_model(monkeypatch, raising_model(ModelHTTPError(status_code=401, model_name="m", body=f"invalid key: {sentinel_key}")))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == status_auth_failed
    assert sentinel_key not in result.detail
    assert sentinel_key not in str(result.as_dict())


@pytest.mark.parametrize("key_env", ["GOOGLE_API_KEY", "GEMINI_API_KEY"])
def test_google_key_value_is_redacted(monkeypatch: pytest.MonkeyPatch, key_env) -> None:
    from harnessvla.planner.gemini_cli import GeminiCliPlanner

    monkeypatch.setenv(key_env, sentinel_key)
    patch_model(monkeypatch, raising_model(ModelHTTPError(status_code=401, model_name="m", body=sentinel_key)))
    result = check_llm(LlmCheckRequest(planner="api", model="google:m"))

    assert result.status == status_auth_failed
    assert sentinel_key not in str(result.as_dict())
    assert check_mod.redact_secrets(sentinel_key) == f"<{key_env}>"
    assert GeminiCliPlanner.create_secret_redactor()(sentinel_key) == f"<{key_env}>"


# Serialisation


def test_as_dict_exposes_the_full_documented_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)
    patch_model(monkeypatch, reply_model("ok"))

    payload = check_llm(LlmCheckRequest(planner="api", model="anthropic:m")).as_dict()

    assert set(payload) == {
        "ok",
        "status",
        "planner",
        "model",
        "credential_env",
        "credential_present",
        "base_url",
        "base_url_env",
        "detail",
        "reply",
        "latency_s",
    }


# SDK backends


@pytest.mark.parametrize("planner", ["claude_code", "codex"])
def test_sdk_backends_report_sdk_error_when_the_package_is_absent(monkeypatch: pytest.MonkeyPatch, planner: str) -> None:
    import builtins

    blocked = {"claude_agent_sdk", "harnessvla.planner.codex_planner"}
    real_import = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in blocked:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    result = check_llm(LlmCheckRequest(planner=planner, model="m"))

    assert result.ok is False
    assert result.status == status_sdk_error


def test_claude_code_defaults_to_sonnet_and_reports_its_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    """未配置环境密钥时仍允许使用 CLI 登录探测。"""
    monkeypatch.setattr(check_mod, "has_cli_login", lambda planner: True)
    # Patched at the SDK boundary, so the probe's own parsing stays under test.
    import claude_agent_sdk
    from claude_agent_sdk import TextBlock

    seen: dict[str, Any] = {}

    async def fake_query(*, prompt: str, options: Any):
        seen["model"] = options.model
        yield _assistant([TextBlock(text="ok")])
        yield result_message(result="ok")

    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert seen["model"] == "sonnet"
    assert result.ok is True
    assert result.reply == "ok"
    assert result.credential_env == "ANTHROPIC_API_KEY"
    assert result.credential_present is False


def test_codex_probe_runs_without_an_mcp_server(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_config(base_url: str | None = None) -> Any:
        seen["base_url"] = base_url
        return object()

    def fake_probe(config: Any, *, prompt: str, model: str | None, timeout_s: int) -> str:
        seen["prompt"] = prompt
        seen["model"] = model
        seen["timeout_s"] = timeout_s
        return "ok"

    # A credential is present, so the probe gets the full default budget.
    monkeypatch.setenv("CODEX_API_KEY", sentinel_key)
    monkeypatch.setattr("harnessvla.planner.codex_planner.build_probe_config", fake_config)
    monkeypatch.setattr("harnessvla.planner.codex_planner.run_probe_turn", fake_probe)
    result = check_llm(LlmCheckRequest(planner="codex", model="gpt-5.5"))

    assert result.ok is True
    assert seen["model"] == "gpt-5.5"
    assert seen["timeout_s"] == default_timeout_s["codex"]
    assert seen["prompt"] == probe_prompt
    assert result.credential_env == "CODEX_API_KEY"


def test_codex_probe_failure_is_classified_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEX_API_KEY", sentinel_key)

    def failing_probe(config: Any, **kwargs: Any) -> str:
        raise RuntimeError("HTTP 401 Unauthorized")

    monkeypatch.setattr("harnessvla.planner.codex_planner.build_probe_config", lambda base_url=None: object())
    monkeypatch.setattr("harnessvla.planner.codex_planner.run_probe_turn", failing_probe)
    result = check_llm(LlmCheckRequest(planner="codex"))

    assert result.ok is False
    assert result.status == status_auth_failed


def test_codex_probe_timeout_reports_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def timing_out_probe(config: Any, **kwargs: Any) -> str:
        raise TimeoutError("the Codex SDK did not finish within 90s.")

    monkeypatch.setenv("CODEX_API_KEY", sentinel_key)
    monkeypatch.setattr("harnessvla.planner.codex_planner.build_probe_config", lambda base_url=None: object())
    monkeypatch.setattr("harnessvla.planner.codex_planner.run_probe_turn", timing_out_probe)
    result = check_llm(LlmCheckRequest(planner="codex"))

    assert result.status == status_network_error


@pytest.mark.parametrize("key_present", [False, True])
@pytest.mark.parametrize("timeout_s", [None, 120])
@pytest.mark.parametrize("backend", ["gemini_cli", "opencode"])
def test_acp_probe_uses_harness_configuration_and_exact_optional_model(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, key_present: bool, timeout_s: int | None, backend: str
) -> None:
    import harnessvla.planner.gemini_cli as gemini_cli
    from harnessvla.planner.opencode_planner import OpenCodePlanner

    caplog.set_level("INFO", logger=check_mod.logger.name)
    monkeypatch.setattr(check_mod.logger, "handlers", [caplog.handler])
    seen: dict[str, Any] = {}
    if key_present:
        monkeypatch.setenv("GEMINI_API_KEY", sentinel_key)

    def fake_probe(self, prompt: str) -> str:
        seen.update(prompt=prompt, model=self._model, timeout_s=self._timeout_s)
        return "ok"

    planner_class = gemini_cli.GeminiCliPlanner if backend == "gemini_cli" else OpenCodePlanner
    monkeypatch.setattr(planner_class, "probe", fake_probe)
    probe_result = check_llm(LlmCheckRequest(planner=backend, model="provider/exact-model", timeout_s=timeout_s))

    assert probe_result.ok is True
    assert probe_result.reply == "ok"
    assert f"probe budget: {seen['timeout_s']}s" in caplog.text
    assert probe_result.credential_env is None
    assert probe_result.credential_present is None
    assert probe_result.base_url_env is None
    assert probe_result.base_url is None
    assert seen == {
        "prompt": probe_prompt,
        "model": "provider/exact-model",
        "timeout_s": timeout_s or (cli_login_timeout_s if backend == "gemini_cli" and not key_present else default_timeout_s[backend]),
    }


@pytest.mark.parametrize(
    ("message", "status"),
    [
        ("TypeError: fetch failed sending request", status_network_error),
        ("Login failed", status_auth_failed),
        ("API key rejected", status_auth_failed),
        (None, status_missing_api_key),
    ],
)
def test_gemini_cli_probe_classifies_backend_errors(monkeypatch: pytest.MonkeyPatch, message: str | None, status: str) -> None:
    from acp import RequestError
    import harnessvla.planner.gemini_cli as gemini_cli

    def fail(self, prompt: str) -> str:
        if message is None:
            raise RequestError.auth_required()
        raise RuntimeError(message)

    monkeypatch.setattr(gemini_cli.GeminiCliPlanner, "probe", fail)

    result = check_llm(LlmCheckRequest(planner="gemini_cli"))

    assert result.status == status


# 缺少环境密钥时仍检查 CLI 登录并执行探测，仅缩短预算。


def test_a_login_file_is_detected_as_a_credential(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.undo()  # drop the autouse _has_cli_login stub
    login = tmp_path / "auth.json"
    login.write_text("{}")
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {"codex": (str(login),)})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})

    assert check_mod.has_cli_login("codex") is True
    assert check_mod.has_cli_login("claude_code") is False


def test_the_macos_keychain_counts_as_a_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """通过 Keychain 检测 macOS Claude 登录。"""
    monkeypatch.undo()  # drop the autouse _has_cli_login stub
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(check_mod.sys, "platform", "darwin")
    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        seen["cmd"] = cmd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(check_mod.subprocess, "run", fake_run)

    assert check_mod.has_cli_login("claude_code") is True
    # Existence only: -w would read the secret and prompt for the Keychain.
    assert "-w" not in seen["cmd"]


def test_the_keychain_is_not_consulted_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # drop the autouse _has_cli_login stub
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(check_mod.sys, "platform", "linux")

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the keychain must not be consulted off macOS")

    monkeypatch.setattr(check_mod.subprocess, "run", explode)

    assert check_mod.has_cli_login("claude_code") is False


def test_a_broken_keychain_lookup_is_not_a_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # drop the autouse _has_cli_login stub
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(check_mod.sys, "platform", "darwin")

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise OSError("security binary is missing")

    monkeypatch.setattr(check_mod.subprocess, "run", explode)

    assert check_mod.has_cli_login("claude_code") is False


gateway_config = """
model_provider = "gateway"

[model_providers.gateway]
base_url = "https://gateway.invalid/v1"
wire_api = "responses"
http_headers = { "X-Api-Key" = "from-config" }
"""


@pytest.mark.parametrize(
    ("config", "base_url", "expected"),
    [
        (gateway_config, None, True),
        # HarnessVLA's CODEX_BASE_URL provider replaces the configured one.
        (gateway_config, "https://other.invalid", False),
        (gateway_config + "requires_openai_auth = true\n", None, False),
        ('model = "gpt-5.5"\n', None, False),
        ("not = [valid toml", None, False),
        (None, None, False),
    ],
)
def test_a_codex_config_provider_without_openai_login_counts_as_a_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, config: str | None, base_url: str | None, expected: bool
) -> None:
    """网关请求头凭证可保存在 Codex 配置文件中。"""
    monkeypatch.undo()  # drop the autouse _has_cli_login stub
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    if base_url is None:
        monkeypatch.delenv("CODEX_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("CODEX_BASE_URL", base_url)
    if config is not None:
        (tmp_path / "config.toml").write_text(config)

    assert check_mod.has_cli_login("codex") is expected
    assert check_mod.has_cli_login("claude_code") is False


@pytest.mark.parametrize(("planner", "key_env"), [("claude_code", "ANTHROPIC_API_KEY"), ("codex", "CODEX_API_KEY")])
def test_no_credential_at_all_fails_without_sending_a_request(monkeypatch: pytest.MonkeyPatch, planner: str, key_env: str) -> None:
    """无可用凭证时尽早报告配置问题。"""

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no request may be sent without a credential")

    monkeypatch.setattr(check_mod, "run_claude_probe", explode)
    monkeypatch.setattr("harnessvla.planner.codex_planner.build_probe_config", lambda base_url=None: object())
    monkeypatch.setattr("harnessvla.planner.codex_planner.run_probe_turn", explode)

    result = check_llm(LlmCheckRequest(planner=planner))

    assert result.status == status_missing_api_key
    assert key_env in result.detail
    assert "CLI login" in result.detail
    # No request was made, so there is no latency to report.
    assert result.latency_s is None


@pytest.mark.parametrize("planner", ["claude_code", "codex"])
def test_a_cli_login_shortens_the_probe_budget(planner: str) -> None:
    request = LlmCheckRequest(planner=planner)

    budget = check_mod.get_sdk_probe_timeout(request, cli_login_only=True)

    assert budget == cli_login_timeout_s
    assert cli_login_timeout_s < default_timeout_s[planner]


def test_the_cli_login_budget_clears_a_measured_cold_probe() -> None:
    """探测预算应容纳实际冷启动延迟。"""
    assert cli_login_timeout_s > 15.3


@pytest.mark.parametrize("planner", ["claude_code", "codex"])
def test_an_env_var_keeps_the_full_probe_budget(planner: str) -> None:
    request = LlmCheckRequest(planner=planner)

    budget = check_mod.get_sdk_probe_timeout(request, cli_login_only=False)

    assert budget == default_timeout_s[planner]


def test_an_explicit_timeout_survives_the_cli_login_shortcut() -> None:
    request = LlmCheckRequest(planner="codex", timeout_s=45)

    assert check_mod.get_sdk_probe_timeout(request, cli_login_only=True) == 45


def test_a_cli_login_counts_as_a_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    """已登录但无环境密钥时不误报或错误缩短预算。"""
    monkeypatch.setattr(check_mod, "has_cli_login", lambda planner: True)

    async def never_finishes(sdk: Any, model: str) -> str:
        await asyncio.sleep(30)
        return "unreachable"

    monkeypatch.setattr(check_mod, "run_claude_probe", never_finishes)
    result = check_llm(LlmCheckRequest(planner="claude_code", timeout_s=1))

    assert result.status == status_network_error


MODEL_ID = "definitely-not-a-real-model"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        # Both verbatim from the same gateway, hours apart. The wording moved;
        # the echoed model id did not.
        (f'unexpected status 404 Not Found: Model "{MODEL_ID}" is not available for this group, url: https://gateway.example/responses', status_invalid_model),
        (
            f'unexpected status 404 Not Found: Model "{MODEL_ID}" is not '
            "supported by any configured account in this group, "
            "url: https://gateway.example/responses",
            status_invalid_model,
        ),
        # 真实 SDK 错误可能没有状态码，分类不能依赖状态码存在。
        (
            "ResultError: Claude Code returned an error result: There's an "
            f"issue with the selected model ({MODEL_ID}). It may not exist or "
            "you may not have access to it. (exit code: 1)",
            status_invalid_model,
        ),
        # Wording this rule has never seen, to prove it does not depend on it.
        (f"HTTP 422: the model {MODEL_ID} cannot be served right now", status_invalid_model),
        # A 4xx that names no model is a bad endpoint, not a bad model.
        ("unexpected status 404 Not Found: no route for /v1/chat", status_sdk_error),
        # The model id in a 5xx is incidental; the server is the problem.
        (f"500 Internal Server Error while serving {MODEL_ID}", status_provider_error),
    ],
)
def test_a_4xx_naming_the_requested_model_is_a_model_rejection(message: str, expected: str) -> None:
    """根据请求模型标识识别网关改写的模型错误。"""
    status = check_mod.classify_sdk_failure(RuntimeError(message), key_present=True, model=MODEL_ID)

    assert status == expected


def test_auth_network_and_server_failures_win_over_the_model_rule() -> None:
    """排除其他错误后才能使用模型名规则。"""
    for message, expected in (
        (f"401 Unauthorized while requesting {MODEL_ID}", status_auth_failed),
        (f"connection reset while requesting {MODEL_ID}", status_network_error),
        (f"500 Internal Server Error serving {MODEL_ID}", status_provider_error),
        (f"429 rate limit reached for {MODEL_ID}", status_provider_error),
    ):
        status = check_mod.classify_sdk_failure(RuntimeError(message), key_present=True, model=MODEL_ID)
        assert status == expected, message


def test_a_model_id_too_short_to_be_distinctive_is_not_matched() -> None:
    status = check_mod.classify_sdk_failure(RuntimeError("404 not found: o3 lookup failed"), key_present=True, model="o3")

    assert status == status_sdk_error


@pytest.mark.parametrize(
    ("message", "key_present", "expected"),
    [
        ("HTTP 401 Unauthorized", False, status_auth_failed),
        ("authentication failed", True, status_auth_failed),
        ("not logged in", False, status_missing_api_key),
        ("please run login", True, status_auth_failed),
        ("failed to resolve host", False, status_network_error),
        ("429 rate limit exceeded", False, status_provider_error),
        ("400 model does not exist", True, status_invalid_model),
        ("unknown model 'gpt-9'", True, status_invalid_model),
        ("HTTP 400 Bad Request", True, status_invalid_model),
        # Verbatim from a Codex probe against a real gateway: the status is
        # 404, not 400, and the wording matches none of the phrases above.
        (
            'unexpected status 404 Not Found: Model "definitely-not-a-real-model" '
            "is not available for this group, url: https://gateway.example/responses, "
            "cf-ray: a37dbb0389e965c9-FRA",
            True,
            status_invalid_model,
        ),
        # Verbatim from the Claude Code SDK.
        ('[claude-code:unrecognized_model] {"model":"nope"}', True, status_invalid_model),
        # "400" inside a larger number must not trip the bare-status fallback.
        ("served 2400 tokens then crashed", False, status_sdk_error),
        # A bare 404 with no model wording is a bad endpoint, not a bad model.
        ("unexpected status 404 Not Found: no route for /v1/chat", False, status_sdk_error),
        ("something entirely unexpected", False, status_sdk_error),
    ],
)
def test_sdk_error_messages_are_classified(message: str, key_present: bool, expected: str) -> None:
    status = check_mod.classify_sdk_failure(RuntimeError(message), key_present=key_present)

    assert status == expected


def test_sdk_backend_timeout_reports_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # With a credential in hand a timeout really is a transport failure.
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)

    async def never_finishes(sdk: Any, model: str) -> str:
        await asyncio.sleep(30)
        return "unreachable"

    monkeypatch.setattr(check_mod, "run_claude_probe", never_finishes)
    result = check_llm(LlmCheckRequest(planner="claude_code", timeout_s=1))

    assert result.status == status_network_error


# 使用真实 SDK 消息类型验证非空助手回复的提取。


def test_claude_sdk_message_types_carry_the_fields_the_probe_reads() -> None:
    """固定 SDK 消息接口，避免把用户回显当作助手回复。"""
    import claude_agent_sdk as sdk

    assert "content" in sdk.AssistantMessage.__annotations__
    assert "text" in sdk.TextBlock.__annotations__
    # The structured error channels the probe must classify from.
    assert "error" in sdk.AssistantMessage.__annotations__
    assert "api_error_status" in sdk.ResultMessage.__annotations__
    assert "is_error" in sdk.ResultMessage.__annotations__
    # The trap: a user message carries content too.
    assert "content" in sdk.UserMessage.__annotations__
    # Thinking text lives under a different field and must not be collected.
    assert "text" not in sdk.ThinkingBlock.__annotations__
    assert "thinking" in sdk.ThinkingBlock.__annotations__


def _assistant(content: Any, **kwargs: Any) -> Any:
    from claude_agent_sdk import AssistantMessage

    return AssistantMessage(content=content, model="claude-test", **kwargs)


def result_message(**kwargs: Any) -> Any:
    from claude_agent_sdk import ResultMessage

    defaults: dict[str, Any] = {"subtype": "success", "duration_ms": 10, "duration_api_ms": 10, "is_error": False, "num_turns": 1, "session_id": "s1"}
    return ResultMessage(**{**defaults, **kwargs})


def test_probe_ignores_the_echoed_user_prompt() -> None:
    """用户提示词回显不属于模型回复。"""
    from claude_agent_sdk import UserMessage

    assert check_mod.extract_assistant_text(UserMessage(content=probe_prompt)) == []


def test_probe_collects_only_assistant_text_blocks() -> None:
    from claude_agent_sdk import TextBlock, ThinkingBlock

    message = _assistant([ThinkingBlock(thinking="pondering", signature="sig"), TextBlock(text="ok")])

    assert check_mod.extract_assistant_text(message) == ["ok"]


def test_probe_ignores_system_and_result_messages() -> None:
    from claude_agent_sdk import SystemMessage

    assert check_mod.extract_assistant_text(SystemMessage(subtype="init", data={})) == []
    assert check_mod.extract_assistant_text(result_message(result="ok")) == []


def patch_claude_query(monkeypatch: pytest.MonkeyPatch, messages: list[Any]) -> None:
    """在 SDK 边界替换请求函数，保留解析流程测试。"""
    import claude_agent_sdk

    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel_key)

    async def fake_query(*, prompt: str, options: Any):
        for message in messages:
            yield message

    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)


def test_claude_code_success_reads_the_assistant_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    from claude_agent_sdk import TextBlock, UserMessage

    patch_claude_query(monkeypatch, [UserMessage(content=probe_prompt), _assistant([TextBlock(text="ok")]), result_message(result="ok")])

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.ok is True
    assert result.reply == "ok"


def test_claude_code_echo_only_stream_is_not_a_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """模型未回复，仅返回用户提示词回显。"""
    from claude_agent_sdk import UserMessage

    patch_claude_query(monkeypatch, [UserMessage(content=probe_prompt), _assistant([]), result_message(is_error=True, subtype="error")])

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.ok is False, "an echoed prompt must not count as a reply"


@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [
        ("authentication_failed", status_auth_failed),
        ("billing_error", status_provider_error),
        ("rate_limit", status_provider_error),
        ("invalid_request", status_provider_error),
        ("server_error", status_provider_error),
    ],
)
def test_claude_code_structured_error_is_classified(monkeypatch: pytest.MonkeyPatch, sdk_error: str, expected: str) -> None:
    """保留 SDK 类型化错误，不压平错误信息。"""
    patch_claude_query(monkeypatch, [_assistant([], error=sdk_error), result_message(is_error=True, subtype="error")])

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.ok is False
    assert result.status == expected
    assert sdk_error in result.detail


def test_claude_code_api_error_status_401_is_auth_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_claude_query(monkeypatch, [_assistant([]), result_message(is_error=True, subtype="error", api_error_status=401)])

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.status == status_auth_failed


def test_claude_code_api_error_status_400_is_invalid_model(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_claude_query(monkeypatch, [_assistant([]), result_message(is_error=True, subtype="error", api_error_status=400)])

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.status == status_invalid_model


def test_claude_code_api_error_status_429_is_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_claude_query(monkeypatch, [_assistant([]), result_message(is_error=True, subtype="error", api_error_status=429)])

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.status == status_provider_error
