# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""提供动作模型客户端基类，统一 VLA/WAM 预测请求的 RPC 调用。"""

from __future__ import annotations
from typing import Any
import numpy as np
from harnessvla.robots.components.am_contracts import AMControlSpec, WAMModelMeta, WAMPrediction, WAMRequest
from harnessvla.utils.rpc import RpcClient


class BaseAMClient:
    """持有 RPC 传输连接，由子类定义预测契约。"""

    PREDICT_METHOD: str

    def __init__(self, client: Any, *, timeout_s: float) -> None:
        self._client = client
        self._timeout_s = float(timeout_s)

    def _predict(self, *args: Any) -> Any:
        """直接转发子类预测参数，不做转换。"""
        return self._client.call(self.PREDICT_METHOD, args=args, timeout_s=self._timeout_s)


class BaseVLAClient(BaseAMClient):
    """保留已有模型客户端的 VLA RPC 契约。"""

    PREDICT_METHOD = "vla.predict"
    rpc_timeouts_s: dict[str, float] = {"default": 30.0, "predict": 120.0}

    def __init__(self, client: Any) -> None:
        super().__init__(client, timeout_s=self.rpc_timeouts_s["predict"])

    def predict(self, obs: Any, options: dict | None = None) -> Any:
        """根据观测和配置请求一个 VLA 动作块。"""
        return self._predict(obs, options)


class BaseWAMClient(BaseAMClient):
    """连接 WAM RPC，并在连接时读取模型元数据。"""

    PREDICT_METHOD = "wam.predict"

    def __init__(self, client: RpcClient, *, timeout_s: float | None = None) -> None:
        self.model_meta: WAMModelMeta = client.call("wam.get_model_meta", timeout_s=30.0)
        super().__init__(client, timeout_s=timeout_s if timeout_s is not None else self.model_meta.get("prediction_timeout_s", 300.0))

    def validate_contract(self, expected: AMControlSpec) -> None:
        """校验缓存元数据中的平台原生控制契约。"""
        actual = self.model_meta["control"]
        if actual != expected:
            raise ValueError(f"WAM control mismatch: expected={expected!r}, actual={actual!r}")

    def predict(self, request: WAMRequest) -> WAMPrediction:
        """请求动作并在执行前校验形状和数值。"""
        model_metadata = self.model_meta
        prediction = self._predict(request)
        actions = np.asarray(prediction["actions"])
        action_dim = len(model_metadata["control"]["action_schema"])
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != action_dim:
            raise ValueError(f"WAM actions must have non-empty [chunk, {action_dim}] shape")
        chunk_size = model_metadata["chunk_size"]
        if chunk_size is not None and len(actions) != chunk_size:
            raise ValueError(f"WAM prediction must contain {chunk_size} actions")
        if actions.dtype.kind not in "iuf" or not np.isfinite(actions).all():
            raise ValueError("WAM actions must be numeric without NaN or Inf")
        prediction["actions"] = actions
        return prediction

    def reset(self) -> None:
        """新回合开始前清空当前会话的模型历史。"""
        self._client.call("wam.reset", timeout_s=self._timeout_s)

    def close(self) -> None:
        """释放传输会话及模型状态。"""
        self._client.close()
