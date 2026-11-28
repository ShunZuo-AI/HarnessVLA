# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证SAM3 分割 RPC 与结果格式。"""

from __future__ import annotations
import base64
import binascii
import threading
from typing import Any
import pytest
from harnessvla.visual_perception.sam3_server import Sam3Facade, Sam3Result


class StubSam3(Sam3Facade):
    """替换 SAM3 权重加载和推理，不使用 GPU。"""

    def __init__(self, *, height: int = 8, width: int = 8) -> None:
        self._height = height
        self._width = width
        super().__init__("unused-checkpoint")

    def _load(self, checkpoint: str) -> None:
        self._torch = None
        self._model = None
        self._processor = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._image_digest = None
        self._image_state = None

    def _state_for_image(self, image_bytes: bytes) -> dict[str, Any]:
        return {"original_height": self._height, "original_width": self._width}

    def _segment_text(self, state: Any, prompt: str, min_score: float) -> Sam3Result:
        return Sam3Result(found=True, score=1.0, reason=prompt)

    def _segment_point(self, state: Any, row: int, col: int, min_score: float) -> Sam3Result:
        return Sam3Result(found=True, score=1.0, reason=f"{row},{col}")


def image_b64(payload: bytes = b"image-bytes") -> str:
    return base64.b64encode(payload).decode("ascii")


def test_sam3_segment_is_a_readonly_namespaced_rpc() -> None:
    facade = StubSam3()
    assert facade._rpc["sam3.segment"] == facade.segment
    assert "sam3.segment" in facade._readonly_methods
    # The bare name is not a valid RPC method.
    assert "segment" not in facade._rpc


def test_sam3_dispatch_rejects_the_bare_method_name() -> None:
    with pytest.raises(ValueError, match="unknown RPC method"):
        StubSam3()._dispatch("segment", (), {})


def test_sam3_dispatch_routes_the_registered_method() -> None:
    result = StubSam3()._dispatch("sam3.segment", (image_b64(),), {"text_prompt": "the cup"})
    assert result["found"] is True
    assert result["reason"] == "the cup"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "provide exactly one of text_prompt or point"),
        ({"text_prompt": "   "}, "provide exactly one of text_prompt or point"),
        ({"text_prompt": "cup", "point": [0, 0]}, "provide exactly one of text_prompt or point"),
        ({"point": [0]}, r"point must be \[row, col\]"),
        ({"point": "0,0"}, r"point must be \[row, col\]"),
        ({"point": [0, 0], "min_score": "high"}, "min_score must be a number"),
        ({"point": [0, 0], "min_score": 1.5}, "min_score must be between 0 and 1"),
    ],
)
def test_sam3_segment_rejects_bad_arguments(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StubSam3().segment(image_b64(), **kwargs)


@pytest.mark.parametrize("bad_image", [None, 123, b"bytes"])
def test_sam3_segment_rejects_a_non_string_image(bad_image: Any) -> None:
    with pytest.raises(ValueError, match="image_base64 must be a string"):
        StubSam3().segment(bad_image, text_prompt="cup")


def test_sam3_segment_rejects_an_empty_image() -> None:
    with pytest.raises(ValueError, match="image_base64 is empty"):
        StubSam3().segment("", text_prompt="cup")


def test_sam3_segment_rejects_invalid_base64() -> None:
    with pytest.raises(binascii.Error):
        StubSam3().segment("!!!not-base64!!!", text_prompt="cup")


@pytest.mark.parametrize("point", [[4, 0], [0, 5], [-1, 0], [0, -1]])
def test_sam3_segment_rejects_a_point_outside_the_image(point: list[int]) -> None:
    facade = StubSam3(height=4, width=5)
    with pytest.raises(ValueError, match="outside image shape"):
        facade._segment_bytes(b"image-bytes", text_prompt=None, point=point, min_score=0.2)


def test_sam3_segment_bytes_routes_text_and_point_prompts() -> None:
    facade = StubSam3()
    text_result = facade._segment_bytes(b"image-bytes", text_prompt="the cup", point=None, min_score=0.2)
    point_result = facade._segment_bytes(b"image-bytes", text_prompt=None, point=[1, 2], min_score=0.2)
    assert text_result.reason == "the cup"
    assert point_result.reason == "1,2"


def test_sam3_result_to_dict_drops_none_fields() -> None:
    assert Sam3Result(found=False).to_dict() == {"found": False}
    assert Sam3Result(found=True, score=0.5, reason=None).to_dict() == {"found": True, "score": 0.5}
