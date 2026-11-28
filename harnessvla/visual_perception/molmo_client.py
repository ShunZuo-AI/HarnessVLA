# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""请求 Molmo 视觉定位服务，返回选定图像点和定位状态。"""

from __future__ import annotations
import base64
import io
import math
from dataclasses import dataclass
from typing import Any, Literal
import imageio.v2 as imageio
import numpy as np
from harnessvla.utils.rpc import RpcClient


@dataclass(frozen=True)
class MolmoResult:
    """表示目标物体或部位上的可见像素点。"""

    found: bool
    point_xy: tuple[float, float] | None = None
    image_size: tuple[int, int] | None = None
    answer: str | None = None


class MolmoClient:
    """通过 RPC 调用 Molmo 定位服务。"""

    def __init__(self, client: RpcClient, *, timeout_s: float = 180.0, point_mode: Literal["manipulation", "native"] = "manipulation") -> None:
        if point_mode not in ("manipulation", "native"):
            raise ValueError("point_mode must be manipulation or native")
        self._client = client
        self._timeout_s = timeout_s
        self._point_mode = point_mode

    def ground(self, image: bytes | bytearray | memoryview | np.ndarray, query: str) -> MolmoResult:
        """在图像中定位描述的目标。"""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ground requires a non-empty query")

        if isinstance(image, np.ndarray):
            buffer = io.BytesIO()
            imageio.imwrite(buffer, image, format="png")
            image_bytes = buffer.getvalue()
        else:
            image_bytes = bytes(image)

        kwargs = {"image_base64": base64.b64encode(image_bytes).decode("ascii"), "query": query.strip()}
        # Keep existing Flash requests compatible with the default RPC contract.
        if self._point_mode != "manipulation":
            kwargs["point_mode"] = self._point_mode
        payload = self._client.call("molmo.ground", kwargs=kwargs, timeout_s=self._timeout_s)
        return self._decode_result(payload)

    def verify(self, image: bytes, query: str | None, *, isolated: bool = False) -> str:
        """返回本地模型对候选身份图像的判断。"""
        payload = self._client.call(
            "molmo.verify", kwargs={"image_base64": base64.b64encode(image).decode("ascii"), "query": query, "isolated": isolated}, timeout_s=self._timeout_s
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
            raise RuntimeError("invalid Molmo identity response")
        return payload["answer"]

    @staticmethod
    def _decode_result(payload: Any) -> MolmoResult:
        if not isinstance(payload, dict):
            raise RuntimeError(f"invalid Molmo ground response: {payload!r}")
        answer = payload.get("answer")
        size = payload.get("image_size")
        image_size = None
        if size is not None:
            if not isinstance(size, list) or len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
                raise RuntimeError(f"invalid Molmo image_size: {size!r}")
            image_size = (size[0], size[1])
        point = payload.get("point_xy")
        if point is None:
            return MolmoResult(found=False, image_size=image_size, answer=answer)
        if not isinstance(point, list) or len(point) != 2:
            raise RuntimeError(f"invalid Molmo point_xy: {point!r}")
        try:
            column, row = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exception:
            raise RuntimeError(f"invalid Molmo point_xy: {point!r}") from exception
        if not math.isfinite(column) or not math.isfinite(row):
            raise RuntimeError(f"invalid Molmo point_xy: {point!r}")
        return MolmoResult(found=True, point_xy=(column, row), image_size=image_size, answer=answer)
