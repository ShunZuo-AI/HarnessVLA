# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证Molmo 视觉服务。"""

from __future__ import annotations
import base64
import binascii
import io
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
import pytest
from PIL import Image
from harnessvla.visual_perception.molmo_client import MolmoClient
from harnessvla.visual_perception.molmo_server import MolmoFacade, MolmoResult, parse_point


class StubMolmo(MolmoFacade):
    """替换 Molmo 权重加载和推理，不使用 GPU。"""

    def _load(self, checkpoint: str) -> None:
        self._torch = None
        self._model = None
        self._processor = None
        self._lock = threading.Lock()


class InferenceMolmo(MolmoFacade):
    """不加载 GPU 权重，验证真实提示词和像素转换。"""

    def __init__(self, answer):
        self.answer = answer
        super().__init__("unused-checkpoint")

    def _load(self, checkpoint):
        self._lock = threading.Lock()
        self._torch = SimpleNamespace(inference_mode=nullcontext)
        input_ids = SimpleNamespace(shape=(1, 2))
        input_ids.to = lambda device: input_ids

        def apply_chat_template(messages, **kwargs):
            self.messages = messages
            return {"input_ids": input_ids}

        def generate(**kwargs):
            import numpy as np

            self.generation_options = kwargs
            return np.array([[0, 0, 1]])

        self._model = SimpleNamespace(device="cpu", generate=generate)
        self._processor = SimpleNamespace(apply_chat_template=apply_chat_template, tokenizer=SimpleNamespace(decode=lambda *a, **kw: self.answer))


class LoopbackRpcClient:
    def __init__(self, facade):
        self.facade = facade
        self.calls = []

    def call(self, method, *, kwargs=None, timeout_s=None):
        self.calls.append((method, kwargs))
        return self.facade._dispatch(method, (), kwargs or {})


class FakeRpcClient:
    """记录调用并返回预设数据。"""

    def __init__(self, payload: Any) -> None:
        self._payload = payload
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, method: str, *, kwargs: dict | None = None, timeout_s: Any = None):
        self.calls.append((method, kwargs or {}))
        return self._payload


def image_b64(payload: bytes = b"image-bytes") -> str:
    return base64.b64encode(payload).decode("ascii")


def _png():
    buffer = io.BytesIO()
    Image.new("RGB", (800, 400)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_parse_molmo2_point() -> None:
    assert parse_point('<points coords="1 1 399 756"/>') == (399.0, 756.0)
    assert parse_point('<points coords="1 399 756"/>') == (399.0, 756.0)


def test_parse_first_of_multiple_points() -> None:
    assert parse_point('<points coords="1 1 125 875; 2 500 600"/>') == (125.0, 875.0)
    assert parse_point('<points coords="1 125 875; 2 500 600"/>') == (125.0, 875.0)


def test_reject_invalid_or_out_of_range_point() -> None:
    assert parse_point("This isn't in the image.") is None
    assert parse_point('<points coords="1 1 1001 200"/>') is None
    assert parse_point('<points coords="1 1 399"/>') is None
    assert parse_point('<points coords="1 399"/>') is None


def test_molmo_ground_is_a_readonly_namespaced_rpc() -> None:
    facade = StubMolmo("unused-checkpoint")
    assert facade._rpc["molmo.ground"] == facade.ground
    assert "molmo.ground" in facade._readonly_methods
    # The bare name is not a valid RPC method.
    assert "ground" not in facade._rpc


def test_local_identity_uses_same_facade_without_requesting_a_point():
    facade = InferenceMolmo("No.")
    assert "molmo.verify" in facade._readonly_methods
    result = MolmoClient(LoopbackRpcClient(facade)).verify(_png(), "the white mug")
    assert result == "No."
    assert "the white mug" in facade.messages[0]["content"][0]["text"]
    named = InferenceMolmo("white mug")
    assert MolmoClient(LoopbackRpcClient(named)).verify(_png(), None, isolated=True) == "white mug"
    assert "mug" not in named.messages[0]["content"][0]["text"]


def test_molmo_dispatch_rejects_the_bare_method_name() -> None:
    with pytest.raises(ValueError, match="unknown RPC method"):
        StubMolmo("unused-checkpoint")._dispatch("ground", (), {})


def test_molmo_dispatch_routes_the_registered_method() -> None:
    answer = '<points coords="1 250 500"/>'
    result = InferenceMolmo(answer)._dispatch("molmo.ground", (image_b64(_png()),), {"query": "the cup"})
    assert result == {"point_xy": [200.0, 200.0], "answer": answer, "image_size": [800, 400]}


@pytest.mark.parametrize("bad_query", [None, 123, "", "   "])
def test_molmo_ground_requires_a_nonempty_query(bad_query: Any) -> None:
    with pytest.raises(ValueError, match="ground requires a non-empty query"):
        StubMolmo("unused-checkpoint").ground(image_b64(), bad_query)


@pytest.mark.parametrize("bad_image", [None, 123, b"bytes"])
def test_molmo_ground_rejects_a_non_string_image(bad_image: Any) -> None:
    with pytest.raises(ValueError, match="image_base64 must be a string"):
        StubMolmo("unused-checkpoint").ground(bad_image, "the cup")


def test_molmo_ground_rejects_an_empty_image() -> None:
    with pytest.raises(ValueError, match="image_base64 is empty"):
        StubMolmo("unused-checkpoint").ground("", "the cup")


def test_molmo_ground_rejects_invalid_base64() -> None:
    with pytest.raises(binascii.Error):
        StubMolmo("unused-checkpoint").ground("!!!not-base64!!!", "the cup")


def test_molmo_result_to_dict_drops_none_fields() -> None:
    assert MolmoResult().to_dict() == {}
    assert MolmoResult(point_xy=[1.0, 2.0], answer="x").to_dict() == {"point_xy": [1.0, 2.0], "answer": "x"}


def test_molmo_client_calls_the_namespaced_rpc_method() -> None:
    fake_rpc_client = FakeRpcClient({"point_xy": [10.0, 20.0], "image_size": [100, 200]})
    result = MolmoClient(fake_rpc_client).ground(b"fake-png", "the cup")
    method, kwargs = fake_rpc_client.calls[0]
    assert method == "molmo.ground"
    assert kwargs["query"] == "the cup"
    assert kwargs["image_base64"] == base64.b64encode(b"fake-png").decode("ascii")
    assert set(kwargs) == {"query", "image_base64"}
    assert result.found is True
    assert result.point_xy == (10.0, 20.0)
    assert result.image_size == (100, 200)
    assert result.answer is None


def test_molmo_client_reports_a_miss_without_a_point() -> None:
    fake_rpc_client = FakeRpcClient({"answer": "no object here"})
    result = MolmoClient(fake_rpc_client).ground(b"fake-png", "the cup")
    assert result.found is False
    assert result.point_xy is None
    assert result.answer == "no object here"


@pytest.mark.parametrize(
    "answer,expected",
    [
        ('<points coords="1 000 000"/>', (0, 0)),
        ('<points coords="1 1 1000 1000"/>', (799, 399)),
        ("not found", None),
        ('<points coords="1 1 1001 500"/>', None),
        ('<points coords="1 125 750; 2 500 600"/>', None),
        ('<points coords="1 125 750"/><points coords="1 500 600"/>', None),
        ('<points coords="2 1 125 750"/>', None),
    ],
)
def test_native_mode_handles_border_and_unresolved_points(answer, expected):
    facade = InferenceMolmo(answer)
    result = MolmoClient(LoopbackRpcClient(facade), point_mode="native").ground(_png(), "the sealed top lid of the blue-and-yellow soup can")
    assert result.found is (expected is not None)
    assert result.point_xy == expected
    assert result.image_size == (800, 400)
    assert result.answer == answer
    assert facade.messages[0]["content"][0]["text"] == "Point to the sealed top lid of the blue-and-yellow soup can."
    assert facade.generation_options["max_new_tokens"] == 48


def test_default_flash_prompt_generation_and_first_point_are_unchanged():
    facade = InferenceMolmo('<points coords="1 125 750; 2 500 600"/>')
    rpc_client = LoopbackRpcClient(facade)
    result = MolmoClient(rpc_client).ground(_png(), "the cup")
    assert result.point_xy == (100, 300)
    assert set(rpc_client.calls[0][1]) == {"query", "image_base64"}
    assert facade.messages[0]["content"][0]["text"] == (
        "Point to the cup in this robot camera image. Choose the final "
        "safe manipulation point yourself, on visible object surface and "
        "away from edges. Return one point only."
    )
    assert facade.generation_options["max_new_tokens"] == 48
    assert facade.generation_options["do_sample"] is False


def test_reject_unknown_mode_on_client_and_rpc():
    with pytest.raises(ValueError, match="point_mode"):
        MolmoClient(FakeRpcClient({}), point_mode="other")
    with pytest.raises(ValueError, match="point_mode"):
        StubMolmo("unused").ground(image_b64(), "the cup", point_mode="other")


@pytest.mark.parametrize("point", [[float("nan"), 1], [1, "invalid"]])
def test_molmo_client_rejects_invalid_coordinates(point):
    with pytest.raises(RuntimeError, match="invalid Molmo point_xy"):
        MolmoClient(FakeRpcClient({"point_xy": point})).ground(_png(), "the cup")
