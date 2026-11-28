# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""读取和校验外部 MCP 服务的地址、工具范围、认证头与超时配置。"""

from __future__ import annotations
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit
from omegaconf import OmegaConf

#: Server name HarnessVLA uses for its own in-process toolkit server.
harnessvla_server_name = "harnessvla"

#: The ``tools`` value that exposes every tool the server advertises.
all_tools = "*"

#: Allowed server names: the prefix in ``<server>__<tool>``.
name_pattern = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

#: Tool selection for one MCP server. ``"*"`` exposes every tool on the server;
#: a tuple exposes only those tool names.
ToolSelection = tuple[str, ...] | Literal["*"]

#: Placeholder for a credential in serialized run configuration.
REDACTED_VALUE = "<redacted>"


@dataclass(frozen=True)
class McpServerSpec:
    """描述外部流式 HTTP MCP 服务。"""

    name: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    tools: ToolSelection = all_tools
    sync_with_robot: bool = False
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        """拒绝无法安全使用的服务配置。"""
        config_location = f"mcp_servers.{self.name}"
        if not isinstance(self.name, str) or name_pattern.fullmatch(self.name) is None or "__" in self.name or self.name.endswith("_"):
            raise ValueError(f"{config_location}: server name must match {name_pattern.pattern} without '__' or a trailing '_' (tool prefix: <server>__<tool>)")
        if self.name == harnessvla_server_name:
            raise ValueError(f"{config_location}: server name {harnessvla_server_name!r} is reserved for HarnessVLA's own toolkit server")
        if not isinstance(self.url, str) or not self.url.startswith(("http://", "https://")):
            raise ValueError(f"{config_location}.url must be an http(s) URL; only streamable-HTTP MCP servers are supported (got {self.url!r})")
        try:
            parts = urlsplit(self.url)
        except ValueError as exception:
            raise ValueError(f"{config_location}.url is not a valid URL: {exception}") from exception
        if not parts.hostname:
            raise ValueError(f"{config_location}.url must include a hostname (got {self.url!r})")
        if parts.username is not None or parts.password is not None:
            raise ValueError(f"{config_location}.url must not embed credentials; pass them in 'headers'")
        if not isinstance(self.sync_with_robot, bool):
            raise ValueError(f"{config_location}.sync_with_robot must be a boolean; got {type(self.sync_with_robot).__name__}")
        object.__setattr__(self, "tools", parse_tools(self.tools, config_location))
        object.__setattr__(self, "timeout_s", parse_timeout_s(self.timeout_s, f"{config_location}.timeout_s"))


def parse_mcp_servers(raw: Mapping[str, Any] | None) -> tuple[McpServerSpec, ...]:
    """校验并解析 MCP 服务配置。"""
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError("mcp_servers must be a mapping of server name to config")

    try:
        resolved = OmegaConf.to_container(OmegaConf.create(raw), resolve=True)
    except Exception as exception:
        raise ValueError(f"invalid mcp_servers section: {exception}") from exception

    return tuple(parse_one(str(name), value) for name, value in resolved.items())


def load_mcp_config(path: str | Path | None) -> tuple[McpServerSpec, ...]:
    """从共享 YAML 配置读取 MCP 服务。"""
    if path is None:
        return ()
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ValueError(f"MCP config not found: {config_path}")

    from omegaconf import DictConfig, OmegaConf

    try:
        config = OmegaConf.load(config_path)
    except Exception as exception:
        raise ValueError(f"invalid MCP config {config_path}: {exception}") from exception
    if not isinstance(config, DictConfig):
        raise ValueError(f"MCP config must be a mapping: {config_path}")
    try:
        return parse_mcp_servers(config.get("mcp_servers"))
    except ValueError as exception:
        raise ValueError(f"invalid MCP config {config_path}: {exception}") from exception


def merge_mcp_servers(*groups: tuple[McpServerSpec, ...]) -> tuple[McpServerSpec, ...]:
    """合并服务配置组并拒绝重复名称。"""
    merged: list[McpServerSpec] = []
    seen: set[str] = set()
    for group in groups:
        for spec in group:
            if spec.name in seen:
                raise ValueError(f"duplicate MCP server name {spec.name!r}: declared in both shared and robot configs, or twice in one config")
            seen.add(spec.name)
            merged.append(spec)
    return tuple(merged)


def public_spec(spec: McpServerSpec) -> dict[str, Any]:
    """返回可序列化且已脱敏的服务配置。"""
    return {
        "name": spec.name,
        "url": recorded_url(spec.url),
        "headers": dict.fromkeys(spec.headers, REDACTED_VALUE),
        "tools": spec.tools,
        "sync_with_robot": spec.sync_with_robot,
        "timeout_s": spec.timeout_s,
    }


def recorded_url(url: str) -> str:
    """隐藏地址中的查询参数和片段。"""
    parts = urlsplit(url)
    recorded = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    if parts.query:
        recorded += "?" + REDACTED_VALUE
    if parts.fragment:
        recorded += "#" + REDACTED_VALUE
    return recorded


def parse_one(name: str, value: Any) -> McpServerSpec:
    """校验单个 MCP 服务配置项。"""
    where = f"mcp_servers.{name}"
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping with a 'url'")

    valid_keys = {"url", "headers", "tools", "sync_with_robot", "timeout_s"}
    unknown = sorted(set(value) - valid_keys)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}. Valid keys: {sorted(valid_keys)}.")

    raw_sync = value.get("sync_with_robot", False)
    if not isinstance(raw_sync, bool):
        raise ValueError(f"{where}.sync_with_robot must be a boolean; got {raw_sync!r}")

    return McpServerSpec(
        name=name,
        url=value.get("url"),
        headers=parse_headers(value.get("headers"), f"{where}.headers"),
        tools=parse_tools(value.get("tools"), where),
        sync_with_robot=raw_sync,
        timeout_s=parse_timeout_s(value.get("timeout_s"), f"{where}.timeout_s"),
    )


def parse_timeout_s(raw: Any, where: str) -> float | None:
    """校验以秒为单位的可选请求超时。"""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{where} must be a positive number of seconds; got {raw!r}")
    timeout_s = float(raw)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"{where} must be a positive number of seconds; got {raw!r}")
    return timeout_s


def parse_headers(raw: Any, where: str) -> dict[str, str]:
    """校验 HTTP 请求头映射。"""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a mapping of string to string")
    invalid = sorted(key for key, val in raw.items() if not isinstance(val, str))
    if invalid:
        raise ValueError(f"{where} values must be strings; got {invalid}")
    return {str(key): str(val) for key, val in raw.items()}


def parse_tools(raw: Any, where: str) -> ToolSelection:
    """校验工具筛选配置。"""
    if raw is None or raw == all_tools:
        return all_tools
    if isinstance(raw, str):
        raise ValueError(f"{where}.tools must be {all_tools!r} or a list of tool names; got {raw!r}")
    if not isinstance(raw, Sequence):
        raise ValueError(f"{where}.tools must be {all_tools!r} or a list of tool names")
    invalid = [item for item in raw if not isinstance(item, str) or not item]
    if invalid:
        raise ValueError(f"{where}.tools entries must be non-empty strings")
    if all_tools in raw:
        raise ValueError(f"{where}.tools: write {all_tools!r} rather than a list containing it; a list names individual tools")
    if not raw:
        raise ValueError(f"{where}.tools must not be empty; omit it or use {all_tools!r} to expose every tool on the server")
    return tuple(dict.fromkeys(str(item) for item in raw))
