# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""提供动作模型服务端基类，统一注册 VLA/WAM 的 RPC 接口。"""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable
import numpy as np
from harnessvla.robots.components.am_contracts import WAMModelMeta, WAMPrediction, WAMRequest
from harnessvla.utils.rpc import RpcFacade
from harnessvla.utils.rpc.rpc_facade import default_session_timeout_s


class BaseAMFacade(RpcFacade):
    """注册预测和可选元数据接口，复用会话管理。"""

    PREDICT_METHOD: str
    MODEL_META_METHOD: str

    def __init__(
        self, *, model_meta: Mapping[str, Any] | None = None, enable_sessions: bool = False, session_timeout_s: float = default_session_timeout_s
    ) -> None:
        self._model_meta = model_meta
        super().__init__(enable_sessions=enable_sessions, session_timeout_s=session_timeout_s)
        self.register_rpc_methods()

    def register_rpc_methods(self) -> None:
        self._rpc[self.PREDICT_METHOD] = self.predict
        if self._model_meta is not None:
            self._rpc[self.MODEL_META_METHOD] = self.get_model_meta
            self._readonly_methods.add(self.MODEL_META_METHOD)

    def get_model_meta(self, *, session_id: str | None = None) -> Mapping[str, Any]:
        """返回模型提供的元数据，不强制统一字段结构。"""
        if self._model_meta is None:
            raise NotImplementedError("this model does not provide metadata")
        return self._model_meta

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        """按子类定义的输入和输出格式执行推理。"""
        raise NotImplementedError


class BaseVLAFacade(BaseAMFacade):
    """提供 VLA 预测与模型专属 RPC 扩展点。"""

    PREDICT_METHOD = "vla.predict"
    MODEL_META_METHOD = "vla.get_model_meta"


WAMAdapter = tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[Any], WAMPrediction]]


@dataclass(frozen=True)
class WAMAdapterSpec:
    """注册编码、解码和权重元数据工厂。"""

    encode: Callable[..., dict[str, Any]]
    decode: Callable[..., WAMPrediction]
    model_meta: Callable[..., WAMModelMeta]


class BaseWAMFacade(BaseAMFacade):
    """管理独立于模型和仿真器的公共 WAM 路由。"""

    PREDICT_METHOD = "wam.predict"
    MODEL_META_METHOD = "wam.get_model_meta"
    _model_meta: WAMModelMeta

    def __init__(self, model_meta: WAMModelMeta, *, adapter: WAMAdapter, session_timeout_s: float = default_session_timeout_s) -> None:
        self._adapter = adapter
        super().__init__(model_meta=model_meta, enable_sessions=model_meta["uses_sessions"], session_timeout_s=session_timeout_s)

    def register_rpc_methods(self) -> None:
        super().register_rpc_methods()
        self._rpc["wam.reset"] = self.reset

    def predict(self, request: WAMRequest, *, session_id: str | None = None) -> WAMPrediction:
        """校验观测后依次编码、推理和解码。"""
        control = self._model_meta["control"]
        if any(request[key] != control[key] for key in ("embodiment", "action_space")):
            raise ValueError("WAM request does not match the worker's control contract")
        if not isinstance(request["instruction"], str) or not request["instruction"].strip():
            raise ValueError("instruction must be a non-empty string")
        for role in self._model_meta["camera_roles"]:
            image = np.asarray(request["images"].get(role))
            if image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape or image.dtype != np.uint8:
                raise ValueError(f"images.{role} must have non-empty [H, W, 3] uint8 RGB shape")
        for name, size in self._model_meta["state_schema"].items():
            state = np.asarray(request["state"].get(name))
            if state.shape != (size,) or state.dtype.kind not in "iuf" or not np.isfinite(state).all():
                raise ValueError(f"state.{name} must have shape ({size},) without NaN or Inf")
        if shape := self._model_meta.get("joint_target_history_shape"):
            action_history = np.asarray(request.get("joint_target_history"))
            length, width = shape
            if (
                action_history.ndim != 2
                or action_history.shape[1] != width
                or not 1 <= len(action_history) <= length
                or action_history.dtype.kind not in "iuf"
                or not np.isfinite(action_history).all()
            ):
                raise ValueError(f"joint_target_history is required with shape [1..{length}, {width}] and finite numeric values")
        model_input = self._adapter[0](request)
        result = self.predict_native(model_input, session_id=session_id)
        return self._adapter[1](result)

    def predict_native(self, request: dict[str, Any], *, session_id: str | None = None) -> Any:
        """根据编码输入推理，并按配置解码结果。"""
        raise NotImplementedError

    def reset(self, *, session_id: str | None = None) -> dict[str, bool]:
        """释放回合历史，无状态模型无需重置。"""
        self.reset_native(session_id=session_id)
        return {"ok": True}

    def reset_native(self, *, session_id: str | None = None) -> None:
        """清除当前会话缓存的模型状态。"""
        if self._model_meta["uses_sessions"]:
            raise NotImplementedError("session-based WAM workers must implement reset_native")

    def _on_session_drop(self, session_id: str) -> None:
        self.reset_native(session_id=session_id)

    def close(self) -> None:
        """服务关闭时释放剩余模型历史。"""
        for session_id in list(self._sessions):
            self.drop_session(session_id)
        super().close()
