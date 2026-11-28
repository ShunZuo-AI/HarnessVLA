# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""使用本地 Molmo 点定位服务驱动结构化视觉定位 Agent。"""

from __future__ import annotations
from typing import Protocol
from pydantic import BaseModel, FiniteFloat, PositiveInt
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from harnessvla.visual_perception.molmo_client import MolmoResult


class VisualGrounder(Protocol):
    """根据图像和描述选择原始图像列行坐标。"""

    def ground(self, image: bytes, query: str) -> MolmoResult:
        """返回可见目标点或目标缺失结果。"""
        ...


class PointOutput(BaseModel):
    """表示输入图像中至多一个实测点。"""

    xy: tuple[FiniteFloat, FiniteFloat] | None
    image_size: tuple[PositiveInt, PositiveInt]
    answer: str | None = None


class LocalPointAgent:
    """将结构化定位请求转换为本地模型点选调用。"""

    def __init__(self, backend: VisualGrounder):
        self._backend = backend

        def respond(messages, info):
            request = next(part for part in messages[-1].parts if isinstance(part, UserPromptPart))
            query, image = request.content
            result = backend.ground(image.data, query)
            output = PointOutput(xy=result.point_xy if result.found else None, image_size=result.image_size, answer=result.answer)
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output.model_dump(mode="json"))])

        self._agent = Agent(FunctionModel(respond, model_name="local-molmo-point"), output_type=PointOutput, retries=0)

    def verify(self, image: bytes, query: str | None, *, isolated: bool = False) -> str | None:
        """复用注入模型核对身份，旧点选模型不提供身份结论。"""
        verify = getattr(self._backend, "verify", None)
        if verify is None:
            return None
        return verify(image, query, isolated=True) if isolated else verify(image, query)

    def ground(self, image: bytes, query: str) -> MolmoResult:
        result = self._agent.run_sync([query, BinaryContent(data=image, media_type="image/png")]).output
        return MolmoResult(found=result.xy is not None, point_xy=result.xy, image_size=result.image_size, answer=result.answer)
