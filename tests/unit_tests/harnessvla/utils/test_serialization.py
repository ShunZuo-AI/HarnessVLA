# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证数组和嵌套数据的序列化。

Tests for :func:`harnessvla.utils.convert_arrays_to_numpy.to_numpy_tree`."""

from __future__ import annotations
import dataclasses
from typing import Any
import numpy as np
from harnessvla.utils.convert_arrays_to_numpy import to_numpy_tree


class FakeTensor:
    """替代张量接口，单元测试无需依赖 torch。"""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


@dataclasses.dataclass
class FakeObservation:
    state: np.ndarray
    reward: np.float32


def test_tensor_like_values_become_numpy_arrays() -> None:
    array = np.arange(3, dtype=np.float32)
    # CPU tensors convert zero-copy: the array shares memory with the source.
    assert to_numpy_tree(FakeTensor(array)) is array


def test_numpy_arrays_pass_through_unchanged() -> None:
    array = np.arange(3)
    assert to_numpy_tree(array) is array


def test_numpy_scalars_pass_through_unchanged() -> None:
    # np.generic values are pickle-safe as-is and the RPC transports
    # round-trip them with dtype fidelity, so they need no unwrapping.
    for value in (np.float32(1.5), np.bool_(True), np.int64(7)):
        assert to_numpy_tree(value) is value


def test_nested_containers_recurse() -> None:
    value: Any = {"states": [FakeTensor(np.zeros(2))], "info": (np.float32(0.25), {"done": np.bool_(False)})}
    converted_tree = to_numpy_tree(value)
    assert converted_tree["states"][0].tolist() == [0.0, 0.0]
    assert converted_tree["info"][0] == np.float32(0.25)
    assert isinstance(converted_tree["info"][0], np.float32)
    assert converted_tree["info"][1] == {"done": np.bool_(False)}
    assert isinstance(converted_tree["info"][1]["done"], np.bool_)


def test_dataclasses_recurse() -> None:
    result = to_numpy_tree(FakeObservation(np.ones(2), np.float32(3.5)))
    assert isinstance(result, dict)
    assert result["state"].tolist() == [1.0, 1.0]
    assert result["reward"] == np.float32(3.5)
    assert isinstance(result["reward"], np.float32)


def test_plain_values_pass_through() -> None:
    assert to_numpy_tree(None) is None
    assert to_numpy_tree("x") == "x"
    assert to_numpy_tree(3) == 3
