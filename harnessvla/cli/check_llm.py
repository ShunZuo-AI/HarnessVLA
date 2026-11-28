# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""harnessvla-check-llm 的入口，检查规划模型的配置、认证和实际连接。"""

from __future__ import annotations
import argparse
import json
from harnessvla.planner.check_model_connection import (
    CHECK_PLANNERS,
    EXTERNALLY_CONFIGURED_PLANNERS,
    LlmCheckRequest,
    LlmCheckResult,
    check_llm,
    default_timeout_s,
    status_auth_failed,
    status_invalid_model,
    status_missing_api_key,
    status_missing_config,
    status_network_error,
    status_provider_error,
    status_sdk_error,
    status_unsupported_provider,
)


def _parser() -> argparse.ArgumentParser:
    default_timeouts = ", ".join(f"{planner}: {seconds}s" for planner, seconds in default_timeout_s.items())
    argument_parser = argparse.ArgumentParser(prog="harnessvla-check-llm", description=("Check that the configured LLM backend answers a minimal request."))
    argument_parser.add_argument("--planner", default="api", choices=list(CHECK_PLANNERS), help="Planner backend to check.")
    argument_parser.add_argument(
        "--model",
        default=None,
        help="Model id. For the 'api' planner, prefix the provider "
        "(e.g. anthropic:claude-opus-4-8, google:Argon, "
        "openai:gpt-5.5, openai-chat:glm-5.2). For CLI/SDK planners this "
        "overrides their default model.",
    )
    argument_parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "API base URL, for the 'api' planner only. Overrides "
            "ANTHROPIC_BASE_URL / GEMINI_BASE_URL / OPENAI_BASE_URL. Other planners use "
            "their existing backend configuration; passing this flag with "
            "one of them is an error rather than a silent no-op."
        ),
    )
    argument_parser.add_argument("--timeout-s", type=int, default=None, help=f"Wall-clock cap for the check. Defaults per backend ({default_timeouts}).")
    argument_parser.add_argument("--json", action="store_true", dest="as_json", help="Print the structured result as JSON instead of a report.")
    return argument_parser


def _remediation(result: LlmCheckResult) -> str:
    """根据检查失败原因生成终端操作建议。"""
    credential = result.credential_env or "the configured credentials"
    endpoint = result.base_url or result.base_url_env or "the backend configuration"
    missing_credential_hint = (
        f"Set {result.credential_env} in this shell, then retry."
        if result.credential_env
        else "Configure authentication in the backend configuration, then retry."
    )
    hints = {
        status_missing_config: ("Pass --model with a provider prefix, e.g. --model anthropic:claude-opus-4-8."),
        status_unsupported_provider: ("Use a provider HarnessVLA installs: anthropic:, google:, openai:, or openai-chat:."),
        status_missing_api_key: missing_credential_hint,
        status_invalid_model: (f"The provider rejected the model id. Check that --model exists for this backend and is available to {credential}."),
        status_auth_failed: (f"The provider rejected {credential}. Check authentication and endpoint settings ({endpoint})."),
        status_network_error: (f"Nothing answered in time. Check connectivity, any proxy, and endpoint settings ({endpoint})."),
        status_provider_error: ("The provider was reached but refused the request. Check the model id, your quota, and any rate limit."),
        status_sdk_error: ("The backend failed before a reply arrived. Check that its dependency is installed and its configuration is valid."),
    }
    return hints.get(result.status, "")


def _render(result: LlmCheckResult) -> str:
    """将检查结果排版为终端报告。"""
    rows: list[tuple[str, str]] = [("planner", result.planner)]
    if result.model:
        rows.append(("model", result.model))
    if result.credential_env:
        state = "set" if result.credential_present else "not set"
        rows.append(("credential", f"{result.credential_env} ({state})"))
    if result.base_url:
        rows.append(("base url", result.base_url))
    elif result.base_url_env:
        rows.append(("base url", f"{result.base_url_env} (env)"))

    if result.ok:
        latency = f"{result.latency_s:.2f}s" if result.latency_s is not None else "?"
        rows.append(("OK", f'replied in {latency}: "{result.reply}"'))
    else:
        rows.append(("FAILED", result.status))
        if result.detail:
            rows.append(("detail", result.detail))
        if hint := _remediation(result):
            rows.append(("hint", hint))

    width = max(len(label) for label, _ in rows)
    lines = []
    for label, value in rows:
        pad = " " * (width - len(label) + 4)
        indent = " " * (width + 4)
        wrapped = str(value).replace("\n", "\n" + indent)
        lines.append(f"{label}{pad}{wrapped}")
    return "\n".join(lines)


def main() -> int:
    """执行连通性检查并报告结果，成功返回零。"""
    argument_parser = _parser()
    command_line_options = argument_parser.parse_args()
    # Mirrors the run CLI: the flag reaches the api model only, so accepting
    # it for the other backends would test an endpoint the run cannot use.
    if command_line_options.base_url and command_line_options.planner in EXTERNALLY_CONFIGURED_PLANNERS:
        argument_parser.error(f"--base-url applies to the 'api' planner only; {command_line_options.planner} uses its existing backend configuration instead")
    result = check_llm(
        LlmCheckRequest(
            planner=command_line_options.planner,
            model=command_line_options.model,
            base_url=command_line_options.base_url,
            timeout_s=command_line_options.timeout_s,
        )
    )
    if command_line_options.as_json:
        print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    else:
        print(_render(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
