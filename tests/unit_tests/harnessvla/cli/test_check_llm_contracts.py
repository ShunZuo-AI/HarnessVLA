# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证规划模型连接检查。"""

from __future__ import annotations
import json
import sys
from typing import Any
import pytest
from harnessvla.cli import check_llm as check_cli
from harnessvla.planner.check_model_connection import (
    EXTERNALLY_CONFIGURED_PLANNERS,
    LlmCheckRequest,
    LlmCheckResult,
    check_statuses,
    status_auth_failed,
    status_missing_api_key,
    status_ok,
)


def stub_check(monkeypatch: pytest.MonkeyPatch, result: LlmCheckResult) -> dict[str, Any]:
    """替换公共检查器并记录请求。"""
    captured: dict[str, Any] = {}

    def fake_check(request: LlmCheckRequest) -> LlmCheckResult:
        captured["request"] = request
        return result

    monkeypatch.setattr(check_cli, "check_llm", fake_check)
    return captured


def _run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["harnessvla-check-llm", *argv])
    return check_cli.main()


def test_cli_forwards_every_flag_to_the_shared_check(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    captured = stub_check(monkeypatch, LlmCheckResult(ok=True, status=status_ok, planner="api", model="anthropic:m", reply="ok", latency_s=0.42))

    exit_code = _run(monkeypatch, "--planner", "api", "--model", "anthropic:m", "--base-url", "https://gateway.example", "--timeout-s", "7")

    assert exit_code == 0
    request = captured["request"]
    assert request.planner == "api"
    assert request.model == "anthropic:m"
    assert request.base_url == "https://gateway.example"
    assert request.timeout_s == 7


def test_cli_defaults_match_the_run_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = stub_check(monkeypatch, LlmCheckResult(ok=True, status=status_ok, planner="api", reply="ok"))

    _run(monkeypatch)

    request = captured["request"]
    assert request.planner == "api"
    assert request.model is None
    assert request.base_url is None
    # Deliberately unset so the check applies its own short default.
    assert request.timeout_s is None


def test_cli_exits_zero_on_success_and_one_on_any_failure(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    stub_check(monkeypatch, LlmCheckResult(ok=True, status=status_ok, planner="api", reply="ok"))
    assert _run(monkeypatch) == 0

    stub_check(monkeypatch, LlmCheckResult(ok=False, status=status_auth_failed, planner="api"))
    assert _run(monkeypatch) == 1


def test_cli_success_report_shows_reply_and_latency(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    stub_check(
        monkeypatch,
        LlmCheckResult(
            ok=True,
            status=status_ok,
            planner="api",
            model="anthropic:m",
            credential_env="ANTHROPIC_API_KEY",
            credential_present=True,
            reply="ok",
            latency_s=0.42,
        ),
    )

    _run(monkeypatch)
    out = capsys.readouterr().out

    assert "OK" in out
    assert "0.42s" in out
    assert "ANTHROPIC_API_KEY (set)" in out


def test_cli_failure_report_carries_status_detail_and_a_hint(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    stub_check(
        monkeypatch,
        LlmCheckResult(
            ok=False,
            status=status_missing_api_key,
            planner="api",
            model="anthropic:m",
            credential_env="ANTHROPIC_API_KEY",
            credential_present=False,
            detail="ANTHROPIC_API_KEY is not set for provider 'anthropic'.",
        ),
    )

    _run(monkeypatch)
    out = capsys.readouterr().out

    assert "FAILED" in out
    assert status_missing_api_key in out
    assert "ANTHROPIC_API_KEY (not set)" in out
    # Remediation prose is rendered by the CLI, not the shared layer.
    assert "Set ANTHROPIC_API_KEY" in out


def test_remediation_without_metadata_uses_backend_configuration() -> None:
    result = LlmCheckResult(ok=False, status=status_auth_failed, planner="gemini_cli")

    hint = check_cli._remediation(result)

    assert "backend configuration" in hint
    assert "--base-url" not in hint


def test_cli_json_output_is_parseable_and_matches_the_result(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    result = LlmCheckResult(
        ok=False,
        status=status_auth_failed,
        planner="api",
        model="anthropic:m",
        credential_env="ANTHROPIC_API_KEY",
        credential_present=True,
        detail="ModelHTTPError: status_code: 401",
        latency_s=0.31,
    )
    stub_check(monkeypatch, result)

    exit_code = _run(monkeypatch, "--json")
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert payload == result.as_dict()
    assert "hint" not in payload


@pytest.mark.parametrize("planner", EXTERNALLY_CONFIGURED_PLANNERS)
def test_cli_rejects_base_url_for_the_backends_that_ignore_it(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], planner: str) -> None:
    """连通性检查不得接受实际运行会忽略的端点参数。"""
    stub_check(monkeypatch, LlmCheckResult(ok=True, status=status_ok, planner=planner))

    with pytest.raises(SystemExit):
        _run(monkeypatch, "--planner", planner, "--base-url", "https://gateway.example")

    assert "uses its existing backend configuration" in capsys.readouterr().err


def test_cli_keeps_base_url_for_the_api_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = stub_check(monkeypatch, LlmCheckResult(ok=True, status=status_ok, planner="api"))

    _run(monkeypatch, "--planner", "api", "--model", "anthropic:m", "--base-url", "https://gateway.example")

    assert captured["request"].base_url == "https://gateway.example"


def test_cli_rejects_an_unknown_planner_at_the_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["harnessvla-check-llm", "--planner", "telepathy"])

    with pytest.raises(SystemExit) as excinfo:
        check_cli.main()

    assert excinfo.value.code == 2


def test_every_failure_status_has_remediation_text() -> None:
    for status in check_statuses:
        if status == status_ok:
            continue
        hint = check_cli._remediation(LlmCheckResult(ok=False, status=status, planner="api"))
        assert hint, f"no remediation text for {status}"


def test_multiline_detail_stays_aligned_in_the_report(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    stub_check(monkeypatch, LlmCheckResult(ok=False, status=status_auth_failed, planner="api", detail="first line\nsecond line"))

    _run(monkeypatch)
    lines = capsys.readouterr().out.splitlines()
    continuation = [line for line in lines if line.strip() == "second line"]

    assert continuation, "the wrapped detail line is missing"
    assert continuation[0].startswith("    "), "continuation is not indented"
