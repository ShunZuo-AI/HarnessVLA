# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过共享 VLA RPC 接口访问 XPolicyLab 动作模型。"""

from __future__ import annotations
from typing import Any
from harnessvla.robots.components.am_client_base import BaseVLAClient


class XPolicyLabVLAClient(BaseVLAClient):
    """通过统一 VLA 协议访问 XPolicyLab 策略适配器。"""

    def healthz(self) -> dict[str, Any]:
        """读取服务状态。探针结果由远端提供，包含服务端扩展字段。"""
        service_status: dict[str, Any] = self._client.call("healthz")
        return service_status

    def reset(self) -> None:
        self._client.call("reset")
