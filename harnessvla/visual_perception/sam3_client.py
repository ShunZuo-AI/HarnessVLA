# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""请求 SAM3 图像分割，解析掩码、框、分数等结果。"""

from __future__ import annotations
import base64
import io
from dataclasses import dataclass
from typing import Any
import imageio.v2 as imageio
import numpy as np
from harnessvla.utils.rpc import RpcClient


@dataclass(frozen=True)
class Sam3Result:
    """保存 SAM3 最高排名的分割结果。"""

    found: bool
    score: float | None = None
    box: list[float] | None = None
    mask: np.ndarray | None = None
    mask_shape: tuple[int, int] | None = None
    reason: str | None = None


class Sam3Client:
    """通过 RPC 调用 SAM3 分割服务。"""

    def __init__(self, client: RpcClient, *, timeout_s: float = 120.0) -> None:
        self._client = client
        self._timeout_s = timeout_s

    def segment(
        self, image: bytes | bytearray | memoryview | np.ndarray, *, text_prompt: str | None = None, point: list[int] | None = None, min_score: float = 0.2
    ) -> Sam3Result:
        """使用文本或 [row, col] 点坐标执行分割。"""
        prompt = text_prompt.strip() if isinstance(text_prompt, str) else None
        has_text = bool(prompt)
        has_point = point is not None
        if has_text == has_point:
            raise ValueError("segment requires exactly one of text_prompt or point")
        if has_point and (not isinstance(point, list) or len(point) != 2):
            raise ValueError("point must be [row, col]")
        if not 0.0 <= float(min_score) <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        if isinstance(image, np.ndarray):
            buffer = io.BytesIO()
            imageio.imwrite(buffer, image, format="png")
            image_bytes = buffer.getvalue()
        else:
            image_bytes = bytes(image)
        body: dict[str, Any] = {"image_base64": base64.b64encode(image_bytes).decode("ascii"), "min_score": float(min_score)}
        if has_text:
            body["text_prompt"] = prompt
        else:
            body["point"] = [int(point[0]), int(point[1])]

        payload = self._client.call("sam3.segment", kwargs=body, timeout_s=self._timeout_s)
        return self._decode_result(payload)

    @staticmethod
    def _decode_result(payload: Any) -> Sam3Result:
        if not isinstance(payload, dict) or not isinstance(payload.get("found"), bool):
            raise RuntimeError(f"invalid SAM3 segment response: {payload!r}")

        score = payload.get("score")
        if score is not None:
            score = float(score)
        box = payload.get("box")
        if box is not None:
            if not isinstance(box, list) or len(box) != 4:
                raise RuntimeError(f"invalid SAM3 box: {box!r}")
            box = [float(value) for value in box]

        if not payload["found"]:
            return Sam3Result(found=False, score=score, box=box, reason=str(payload.get("reason") or "SAM3 found no mask"))

        mask_payload = payload.get("mask_png_base64")
        shape = payload.get("mask_shape")
        if not isinstance(mask_payload, str) or not mask_payload:
            raise RuntimeError("SAM3 response marked found but omitted mask_png_base64")
        if not isinstance(shape, list) or len(shape) != 2 or not all(isinstance(value, int) and value > 0 for value in shape):
            raise RuntimeError(f"invalid SAM3 mask_shape: {shape!r}")

        try:
            raw = base64.b64decode(mask_payload, validate=True)
            decoded = np.asarray(imageio.imread(io.BytesIO(raw)))
        except Exception as exception:
            raise RuntimeError(f"could not decode SAM3 PNG mask: {exception}") from exception
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        expected_shape = (shape[0], shape[1])
        if decoded.shape != expected_shape:
            raise RuntimeError(f"SAM3 mask shape mismatch: response={expected_shape}, decoded={decoded.shape}")

        mask = decoded > 0
        return Sam3Result(found=True, score=score, box=box, mask=mask, mask_shape=expected_shape)
