# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证π0.5 客户端图像编码和批次形状。"""

from unittest.mock import Mock
import numpy as np
import pytest
from harnessvla.robots.components.pi05_vla_client import Pi05VLAClient


@pytest.mark.parametrize(
    "embodiment,field,shape",
    [
        ("libero", "wrist_images", None),
        ("libero", "wrist_images", (4, 5, 3)),
        ("libero", "extra_view_images", (4, 5, 3)),
        ("franka", "extra_view_images", None),
        ("franka", "extra_view_images", (4, 5, 3)),
        ("franka", "extra_view_images", (2, 4, 5, 3)),
    ],
)
def test_prediction_preserves_optional_camera_wire_format(embodiment, field, shape):
    rpc_client = Mock(call=Mock(return_value=np.zeros((1, 5, 7))))
    pi05_vlaclient = Pi05VLAClient(rpc_client, embodiment=embodiment)
    view = None if shape is None else np.full(shape, 127, dtype=np.float32)
    prediction = pi05_vlaclient.predict({"main_images": np.zeros((4, 5, 3)), "states": np.zeros(8), field: view})
    assert rpc_client.call.call_args.args == ("vla.predict",)
    assert rpc_client.call.call_args.kwargs["args"][1] is None
    assert rpc_client.call.call_args.kwargs["timeout_s"] == 120.0
    assert prediction.shape == (5, 7)
    encoded = rpc_client.call.call_args.kwargs["args"][0][field]
    if view is None:
        assert encoded is None
    else:
        assert encoded.shape == (1, *shape)
        assert encoded.dtype == np.uint8
        np.testing.assert_array_equal(encoded[0], view)
        assert view.dtype == np.float32


@pytest.mark.parametrize(
    "embodiment,field,shape", [("libero", "wrist_images", (2, 4, 5, 3)), ("libero", "extra_view_images", (2, 4, 5, 3)), ("franka", "extra_view_images", (4, 5))]
)
def test_invalid_camera_rank_fails_before_rpc(embodiment, field, shape):
    rpc_client = Mock()
    pi05_vlaclient = Pi05VLAClient(rpc_client, embodiment=embodiment)
    with pytest.raises(ValueError, match="image, got shape"):
        pi05_vlaclient.predict({"main_images": np.zeros((4, 5, 3)), "states": np.zeros(8), field: np.zeros(shape)})
    rpc_client.call.assert_not_called()
