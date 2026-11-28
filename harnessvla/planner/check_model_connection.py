# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""实现规划器连通性和认证检查，并对输出中的敏感信息做脱敏。"""

from __future__ import annotations
import asyncio
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from harnessvla.utils.run_logging import get_logger

logger = get_logger("check")

# Contract

#: The backend replied. Everything else is a failure.
status_ok = "ok"
#: No model id, or an ``api`` model id without a ``provider:`` prefix.
status_missing_config = "missing_config"
#: The provider prefix is not one pydantic-ai can resolve.
status_unsupported_provider = "unsupported_provider"
#: The backend's credential env var is unset or empty.
status_missing_api_key = "missing_api_key"
#: The provider rejected the credential (HTTP 401 / 403).
status_auth_failed = "auth_failed"
#: The provider was reached and rejected the model id (HTTP 400).
status_invalid_model = "invalid_model"
#: DNS, connection, TLS failure, or a timeout.
status_network_error = "network_error"
#: The provider was reached and refused (404, 429, 5xx, ...).
status_provider_error = "provider_error"
#: SDK missing, child process failure, or anything unclassified.
status_sdk_error = "sdk_error"

#: Every status this module can return, in rough severity order.
check_statuses = (
    status_ok,
    status_missing_config,
    status_unsupported_provider,
    status_missing_api_key,
    status_auth_failed,
    status_invalid_model,
    status_network_error,
    status_provider_error,
    status_sdk_error,
)

#: CLI backends sharing the ACP session driver and connection probe.
ACP_PLANNERS = ("gemini_cli", "opencode")

#: 这些后端自行配置端点，不接受 --base-url。
EXTERNALLY_CONFIGURED_PLANNERS = ("claude_code", "codex", *ACP_PLANNERS)

#: Planner backends this module can probe.
CHECK_PLANNERS = ("api", *EXTERNALLY_CONFIGURED_PLANNERS)

#: Diagnostic timeouts, deliberately independent of the 1200s run default.
default_timeout_s = {"api": 30, "claude_code": 90, "codex": 90, "gemini_cli": 90, "opencode": 90}

#: CLI 登录探测使用较短预算，但需容纳冷启动延迟。
cli_login_timeout_s = 25

#: 登录标记仅影响探测预算，缺失时仍执行真实探测。
_CLI_LOGIN_FILES = {"claude_code": ("~/.claude/.credentials.json",), "codex": ("~/.codex/auth.json",)}

#: 只查询 macOS Keychain 条目是否存在，不读取密钥或触发密码提示。
_KEYCHAIN_SERVICES = {"claude_code": "Claude Code-credentials"}

#: The smallest prompt that still proves the model answered.
probe_prompt = "Reply with the single word: ok"

#: Output cap for the probe. Large enough for a word, small enough to be free.
probe_max_tokens = 2048

#: 凭证预检仅提供提示，未知提供商仍交给 SDK 解析。
api_key_env = {"anthropic": "ANTHROPIC_API_KEY", "google": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "openai-chat": "OPENAI_API_KEY"}
api_base_url_env = {"anthropic": "ANTHROPIC_BASE_URL", "google": "GEMINI_BASE_URL", "openai": "OPENAI_BASE_URL", "openai-chat": "OPENAI_BASE_URL"}

#: Credential env vars for the two child-process SDK backends. Both accept an
#: existing CLI login instead, so a missing var is reported but not fatal.
claude_code_key_env = "ANTHROPIC_API_KEY"
claude_code_base_url_env = "ANTHROPIC_BASE_URL"
codex_key_env = "CODEX_API_KEY"
codex_base_url_env = "CODEX_BASE_URL"
#: Cap on how much provider error text is carried in ``detail``.
detail_limit = 2000

#: 报告错误前脱敏凭证值。
secret_env_names = ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY", "HARNESSVLA_CODEX_PROVIDER_KEY")

#: Values shorter than this are too generic to redact without mangling text.
min_secret_len = 8


@dataclass(frozen=True, slots=True)
class LlmCheckRequest:
    """保存一次规划器连通性检查请求。"""

    planner: str = "api"
    model: str | None = None
    base_url: str | None = None
    timeout_s: int | None = None

    def resolved_timeout_s(self) -> int:
        """解析有效超时，未指定时使用后端默认值。"""
        if self.timeout_s is not None:
            return int(self.timeout_s)
        return default_timeout_s.get(self.planner, 30)


@dataclass(frozen=True, slots=True)
class LlmCheckResult:
    """保存连通性检查的结构化结果。"""

    ok: bool
    status: str
    planner: str
    model: str | None = None
    credential_env: str | None = None
    credential_present: bool | None = None
    base_url: str | None = None
    base_url_env: str | None = None
    detail: str = ""
    reply: str = ""
    latency_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """生成 CLI 和 HTTP 共用的 JSON 结果。"""
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "planner": self.planner,
            "model": self.model,
            "credential_env": self.credential_env,
            "credential_present": self.credential_present,
            "base_url": self.base_url,
            "base_url_env": self.base_url_env,
            "detail": self.detail,
            "reply": self.reply,
            "latency_s": self.latency_s,
        }
        if self.extra:
            payload.update(self.extra)
        return payload


# Entry point


def check_llm(request: LlmCheckRequest) -> LlmCheckResult:
    """探测规划后端并分类结果，失败时返回结果对象。"""
    planner = request.planner
    if planner not in CHECK_PLANNERS:
        return LlmCheckResult(
            ok=False,
            status=status_missing_config,
            planner=planner,
            model=request.model,
            detail=(f"unknown planner {planner!r}; expected one of {', '.join(CHECK_PLANNERS)}"),
        )

    if running_loop():
        return LlmCheckResult(
            ok=False,
            status=status_sdk_error,
            planner=planner,
            model=request.model,
            detail=("check_llm() is synchronous and cannot run inside an active event loop; call it from a worker thread instead."),
        )

    checker = {"api": check_api, "claude_code": check_claude_code, "codex": check_codex, **dict.fromkeys(ACP_PLANNERS, check_acp)}[planner]

    # The budget is logged where it is resolved: the SDK backends shorten it
    # when no credential is in sight, so it cannot be stated up front here.
    logger.info("checking planner %s (model=%s)", planner, request.model or "<backend default>")
    try:
        return checker(request)
    except Exception as exception:  # noqa: BLE001 - the contract is to never raise
        return LlmCheckResult(ok=False, status=status_sdk_error, planner=planner, model=request.model, detail=_describe(exception))


def running_loop() -> bool:
    """判断当前线程是否已运行事件循环。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def redact_secrets(text: str) -> str:
    """将文本中的凭证值替换为环境变量名。"""
    for env_name in secret_env_names:
        value = os.environ.get(env_name)
        if value and len(value) >= min_secret_len and value in text:
            text = text.replace(value, f"<{env_name}>")
    return text


def has_cli_login(planner: str) -> bool:
    """检查规划器是否存在本地 CLI 登录文件。"""
    for candidate in _CLI_LOGIN_FILES.get(planner, ()):
        try:
            if Path(candidate).expanduser().is_file():
                return True
        except OSError:
            continue
    if planner == "codex" and codex_provider_skips_openai_login():
        return True
    return has_keychain_login(planner)


def codex_provider_skips_openai_login() -> bool:
    """检查 Codex 是否选择了无需 OpenAI 登录的提供商。"""
    if os.environ.get(codex_base_url_env):
        return False
    home = Path(os.environ.get("CODEX_HOME") or "~/.codex").expanduser()
    try:
        settings = tomllib.loads((home / "config.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    name = settings.get("model_provider", "openai")
    provider = settings.get("model_providers", {}).get(name, {})
    return not provider.get("requires_openai_auth", name == "openai")


def has_keychain_login(planner: str) -> bool:
    """检查 macOS Keychain 登录项是否存在，不读取密钥。"""
    service = _KEYCHAIN_SERVICES.get(planner)
    if service is None or sys.platform != "darwin":
        return False
    try:
        completed = subprocess.run(["security", "find-generic-password", "-s", service], capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def get_sdk_probe_timeout(request: LlmCheckRequest, *, cli_login_only: bool) -> int:
    """计算探测超时，显式设置优先于后端默认值。"""
    if request.timeout_s is not None:
        budget = int(request.timeout_s)
    elif cli_login_only:
        budget = cli_login_timeout_s
    else:
        budget = request.resolved_timeout_s()
    logger.info("probe budget: %ds%s", budget, " (running on a CLI login, no credential env var)" if cli_login_only else "")
    return budget


def _describe(exc: BaseException) -> str:
    """格式化异常，脱敏并限制文本长度。"""
    text = redact_secrets(f"{type(exc).__name__}: {exc}")
    if len(text) > detail_limit:
        return text[:detail_limit] + " …[truncated]"
    return text


# api planner


def check_api(request: LlmCheckRequest) -> LlmCheckResult:
    """用最小请求探测 API 规划器。"""
    model = (request.model or "").strip()
    provider_name = model.split(":", 1)[0] if ":" in model else ""
    credential_variable = api_key_env.get(provider_name)
    if provider_name == "google" and os.environ.get("GOOGLE_API_KEY"):
        credential_variable = "GOOGLE_API_KEY"
    base_url_env = api_base_url_env.get(provider_name)
    key_present = bool(os.environ.get(credential_variable)) if credential_variable else None

    def _result(status: str, **kwargs: Any) -> LlmCheckResult:
        return LlmCheckResult(
            ok=status == status_ok,
            status=status,
            planner="api",
            model=model or None,
            credential_env=credential_variable,
            credential_present=key_present,
            base_url=request.base_url,
            base_url_env=base_url_env,
            **kwargs,
        )

    if not model:
        return _result(
            status_missing_config,
            detail=(
                "the 'api' planner requires a model id; pass --model with a "
                "provider prefix (e.g. 'anthropic:claude-opus-4-8', "
                "'google:Argon', 'openai:gpt-5.5', "
                "'openai-chat:glm-5.2')."
            ),
        )
    if not provider_name:
        return _result(status_missing_config, detail=(f"model {model!r} has no provider prefix; expected '<provider>:<model>', e.g. 'anthropic:{model}'."))
    if credential_variable is not None and not key_present:
        return _result(status_missing_api_key, detail=f"{credential_variable} is not set for provider {provider_name!r}.")

    try:
        from pydantic_ai import Agent, ModelSettings
        from pydantic_ai.exceptions import ModelHTTPError, UserError
        from harnessvla.planner.planner_interface import build_api_model
    except ImportError as exc:
        return _result(status_sdk_error, detail=_describe(exc))

    try:
        api_model = build_api_model(model, request.base_url)
    except UserError as exc:
        return _result(classify_user_error(exc), detail=_describe(exc))
    except ValueError as exc:
        status = status_missing_config if provider_name in api_key_env else status_unsupported_provider
        return _result(status, detail=_describe(exc))

    timeout_s = request.resolved_timeout_s()
    logger.info("probe budget: %ds", timeout_s)
    started = time.monotonic()
    try:
        reply = asyncio.run(asyncio.wait_for(run_api_probe(Agent, ModelSettings, api_model), timeout=timeout_s))
    except (asyncio.TimeoutError, TimeoutError):
        return _result(status_network_error, detail=f"the request did not complete within {timeout_s}s.", latency_s=round(time.monotonic() - started, 3))
    except ModelHTTPError as exc:
        return _result(classify_http_status(exc.status_code), detail=_describe(exc), latency_s=round(time.monotonic() - started, 3))
    except UserError as exc:
        return _result(classify_user_error(exc), detail=_describe(exc))
    except Exception as exc:  # noqa: BLE001 - classified below
        return _result(classify_transport_error(exc), detail=_describe(exc), latency_s=round(time.monotonic() - started, 3))

    latency_s = round(time.monotonic() - started, 3)
    if not reply.strip():
        return _result(status_provider_error, detail="the provider returned an empty response.", latency_s=latency_s)
    return _result(status_ok, reply=reply.strip(), latency_s=latency_s)


async def run_api_probe(agent_cls: Any, settings_cls: Any, api_model: Any) -> str:
    """执行无工具的最小模型请求并返回文本。"""
    agent = agent_cls(api_model)
    result = await agent.run(probe_prompt, model_settings=settings_cls(max_tokens=probe_max_tokens))
    return str(result.output or "")


def classify_http_status(status_code: int | None) -> str:
    """将 HTTP 状态码转换为检查状态。"""
    if status_code in (401, 403):
        return status_auth_failed
    if status_code == 400:
        return status_invalid_model
    return status_provider_error


def classify_user_error(exc: Exception) -> str:
    """将模型配置异常转换为检查状态。"""
    text = str(exc)
    if text.startswith("Unknown model"):
        return status_unsupported_provider
    if "_API_KEY" in text or "environment variable" in text:
        return status_missing_api_key
    return status_sdk_error


def classify_transport_error(exc: Exception) -> str:
    """区分网络传输错误与 SDK 错误。"""
    try:
        import httpx
    except ImportError:
        return status_sdk_error
    if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError)):
        return status_network_error
    return status_sdk_error


# claude_code planner


def check_claude_code(request: LlmCheckRequest) -> LlmCheckResult:
    """用单轮无工具请求探测 Claude SDK。"""
    model = (request.model or "").strip() or "sonnet"
    key_present = bool(os.environ.get(claude_code_key_env))

    def _result(status: str, **kwargs: Any) -> LlmCheckResult:
        return LlmCheckResult(
            ok=status == status_ok,
            status=status,
            planner="claude_code",
            model=model,
            credential_env=claude_code_key_env,
            credential_present=key_present,
            base_url=os.environ.get(claude_code_base_url_env) or None,
            base_url_env=claude_code_base_url_env,
            **kwargs,
        )

    try:
        import claude_agent_sdk
    except ImportError as exc:
        return _result(status_sdk_error, detail=_describe(exc))

    if not key_present and not has_cli_login("claude_code"):
        # 同时检查环境密钥和 CLI 登录，确认没有可用凭证。
        return _result(status_missing_api_key, detail=f"{claude_code_key_env} is not set and no CLI login was found.")
    timeout_s = get_sdk_probe_timeout(request, cli_login_only=not key_present)
    started = time.monotonic()
    try:
        outcome = asyncio.run(asyncio.wait_for(run_claude_probe(claude_agent_sdk, model), timeout=timeout_s))
    except (asyncio.TimeoutError, TimeoutError):
        return _result(
            status_network_error,
            detail=(
                f"the Claude Agent SDK did not respond within {timeout_s}s. The provider, the network, or the local CLI the SDK runs could each cause this."
            ),
            latency_s=round(time.monotonic() - started, 3),
        )
    except Exception as exc:  # noqa: BLE001 - classified below
        return _result(classify_sdk_failure(exc, key_present=key_present, model=model), detail=_describe(exc), latency_s=round(time.monotonic() - started, 3))

    latency_s = round(time.monotonic() - started, 3)
    if (status := classify_claude_outcome(outcome)) is not None:
        return _result(status, detail=describe_claude_failure(outcome), latency_s=latency_s)
    return _result(status_ok, reply=outcome.reply.strip(), latency_s=latency_s)


def describe_claude_failure(outcome: ClaudeProbeOutcome) -> str:
    """格式化 Claude 探测错误，优先使用 SDK 错误字段。"""
    parts: list[str] = []
    if outcome.sdk_error:
        parts.append(f"the Claude Agent SDK reported {outcome.sdk_error}")
    if outcome.api_error_status is not None:
        parts.append(f"HTTP {outcome.api_error_status}")
    if not parts:
        return "the Claude Agent SDK returned no assistant text."
    return redact_secrets("; ".join(parts) + ".")


@dataclass(frozen=True, slots=True)
class ClaudeProbeOutcome:
    """记录一次 Claude SDK 探测结果。"""

    reply: str = ""
    sdk_error: str | None = None
    api_error_status: int | None = None


async def run_claude_probe(sdk: Any, model: str) -> ClaudeProbeOutcome:
    """读取 Claude SDK 探测消息并返回结果。"""
    options = sdk.ClaudeAgentOptions(model=model, max_turns=1, tools=None, allowed_tools=[], mcp_servers={})
    chunks: list[str] = []
    sdk_error: str | None = None
    api_error_status: int | None = None
    async for message in sdk.query(prompt=probe_prompt, options=options):
        chunks.extend(extract_assistant_text(message))
        if isinstance(message, sdk.AssistantMessage):
            sdk_error = sdk_error or getattr(message, "error", None)
        elif isinstance(message, sdk.ResultMessage):
            api_error_status = getattr(message, "api_error_status", None)
    return ClaudeProbeOutcome(reply="".join(chunks), sdk_error=sdk_error, api_error_status=api_error_status)


def extract_assistant_text(message: Any) -> list[str]:
    """从 Claude SDK 消息中提取助手文本。"""
    import claude_agent_sdk as sdk

    if not isinstance(message, sdk.AssistantMessage):
        return []
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return []
    return [block.text for block in content if isinstance(block, sdk.TextBlock) and block.text]


def classify_claude_outcome(outcome: ClaudeProbeOutcome) -> str | None:
    """将探测结果转换为失败状态，成功时返回 None。"""
    if outcome.sdk_error:
        return status_auth_failed if outcome.sdk_error == "authentication_failed" else status_provider_error
    if outcome.api_error_status is not None:
        return classify_http_status(outcome.api_error_status)
    if not outcome.reply.strip():
        return status_provider_error
    return None


# codex planner


def check_codex(request: LlmCheckRequest) -> LlmCheckResult:
    """用无 MCP 服务的单轮请求探测 Codex SDK。"""
    model = (request.model or "").strip() or os.environ.get("CODEX_MODEL") or None
    key_present = bool(os.environ.get(codex_key_env))
    base_url = os.environ.get(codex_base_url_env) or None

    def _result(status: str, **kwargs: Any) -> LlmCheckResult:
        return LlmCheckResult(
            ok=status == status_ok,
            status=status,
            planner="codex",
            model=model,
            credential_env=codex_key_env,
            credential_present=key_present,
            base_url=base_url,
            base_url_env=codex_base_url_env,
            **kwargs,
        )

    try:
        from harnessvla.planner.codex_planner import build_probe_config, run_probe_turn
    except ImportError as exc:
        return _result(status_sdk_error, detail=_describe(exc))

    if not key_present and not has_cli_login("codex"):
        # 同时检查环境密钥和 CLI 登录，确认没有可用凭证。
        return _result(status_missing_api_key, detail=f"{codex_key_env} is not set and no CLI login was found.")
    timeout_s = get_sdk_probe_timeout(request, cli_login_only=not key_present)
    started = time.monotonic()
    try:
        # Turn consumption and timeout/cleanup live in codex.py, next to the
        # planner's own SDK usage, so both share one set of API assumptions.
        reply = run_probe_turn(build_probe_config(base_url), prompt=probe_prompt, model=model, timeout_s=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        return _result(
            status_network_error,
            detail=(f"the Codex SDK did not respond within {timeout_s}s. The provider, the network, or the local CLI the SDK runs could each cause this."),
            latency_s=round(time.monotonic() - started, 3),
        )
    except Exception as exc:  # noqa: BLE001 - classified below
        return _result(classify_sdk_failure(exc, key_present=key_present, model=model), detail=_describe(exc), latency_s=round(time.monotonic() - started, 3))

    latency_s = round(time.monotonic() - started, 3)
    if not reply.strip():
        return _result(status_provider_error, detail="the Codex SDK returned no assistant text.", latency_s=latency_s)
    return _result(status_ok, reply=reply.strip(), latency_s=latency_s)


# ACP harness planners


def check_acp(request: LlmCheckRequest) -> LlmCheckResult:
    """探测 ACP 后端，不挂载机器人工具。"""
    model = (request.model or "").strip() or None
    try:
        from acp import RequestError
        from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
        from harnessvla.planner.gemini_cli import GeminiCliPlanner
        from harnessvla.planner.opencode_planner import OpenCodePlanner
    except ImportError as exc:
        return LlmCheckResult(ok=False, status=status_sdk_error, planner=request.planner, model=model, detail=_describe(exc))

    def _result(status: str, **kwargs: Any) -> LlmCheckResult:
        return LlmCheckResult(ok=status == status_ok, status=status, planner=request.planner, model=model, **kwargs)

    planner_class = GeminiCliPlanner if request.planner == "gemini_cli" else OpenCodePlanner
    timeout_s = get_sdk_probe_timeout(
        request, cli_login_only=request.planner == "gemini_cli" and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    )
    started = time.monotonic()
    try:
        reply = planner_class(output_dir=".", dashboard_events=NullDashboardEventSink(), model=model, timeout_s=timeout_s).probe(probe_prompt)
    except (asyncio.TimeoutError, TimeoutError):
        return _result(
            status_network_error, detail=f"{planner_class.label} did not respond within {timeout_s}s.", latency_s=round(time.monotonic() - started, 3)
        )
    except Exception as exc:  # noqa: BLE001 - classified below
        status = (
            status_missing_api_key
            if isinstance(exc, RequestError) and exc.code == RequestError.auth_required().code
            else classify_sdk_failure(exc, key_present=None, model=model)
        )
        return _result(status, detail=planner_class.create_secret_redactor()(_describe(exc)), latency_s=round(time.monotonic() - started, 3))

    latency_s = round(time.monotonic() - started, 3)
    if not reply.strip():
        return _result(status_provider_error, detail=f"{planner_class.label} returned no assistant text.", latency_s=latency_s)
    return _result(status_ok, reply=reply.strip(), latency_s=latency_s)


def names_the_requested_model(text: str, model: str | None) -> bool:
    """判断错误消息是否包含本次请求的模型标识。"""
    if not model or len(model) < 3:
        # Too short to be distinctive; a bare "o3" would match by accident.
        return False
    return model.lower() in text


def classify_sdk_failure(exc: Exception, *, key_present: bool | None, model: str | None = None) -> str:
    """根据错误消息分类子进程 SDK 故障。"""
    text = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return status_network_error
    if any(token in text for token in ("401", "403", "unauthor", "authentication", "invalid api key")):
        return status_auth_failed
    if any(token in text for token in ("not logged in", "no credentials", "login", "api key")):
        return status_missing_api_key if key_present is False else status_auth_failed
    if any(token in text for token in ("connection", "dns", "resolve", "network", "unreachable", "tls", "fetch failed")):
        return status_network_error
    if any(token in text for token in ("429", "rate limit", "500", "502", "503")):
        return status_provider_error
    # 排除其他错误后，包含请求模型名的错误归为模型错误。
    if names_the_requested_model(text, model):
        return status_invalid_model
    if any(
        token in text
        for token in (
            # Fallback for backends that refuse without echoing the id. Every
            # phrase below was observed from a real backend, not guessed.
            "model does not exist",
            "unknown model",
            "invalid model",
            "model not found",
            "is not available",
            "unrecognized_model",
            "unrecognized model",
        )
    ) or re.search(r"\b400\b", text):
        # 404 也可能由错误端点引起，不能单凭状态码判定模型无效。
        return status_invalid_model
    return status_sdk_error
