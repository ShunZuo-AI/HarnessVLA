# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证Cosmos Policy 服务的本地 RPC 通信。

Exercise Cosmos raw observations across the real HarnessVLA transports."""

from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from environments.simulation.libero.action_models.wam_client import LiberoWAMClient, libero_request
from harnessvla.robots.components.am_facade_base import BaseWAMFacade
from harnessvla.robots.components.cosmos_policy.action_model_server import CosmosPolicyFacade
from harnessvla.robots.components.cosmos_policy.adapter import make_adapter


@pytest.fixture
def raw_obs():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[0] = [1, 2, 3]
    image[-1] = [4, 5, 6]
    return {
        "agentview_image": image,
        "robot0_eye_in_hand_image": image + 10,
        "robot0_gripper_qpos": np.array([0.04, -0.04]),
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
        "robot0_eef_quat": np.array([0, 0, 0, -1.0]),
        "task_descriptions": "pick up the bowl",
        "segmentation": object(),
    }


@pytest.fixture
def facade():
    facade = CosmosPolicyFacade.__new__(CosmosPolicyFacade)
    capabilities, adapter = make_adapter("libero", "test")
    BaseWAMFacade.__init__(facade, capabilities, adapter=adapter)
    facade._cfg = SimpleNamespace(seed=1, num_denoising_steps_action=5)
    facade._model = facade._dataset_stats = None
    facade._predict_future = facade._cached_instructions_only = False
    facade._text_embeddings = {}
    facade._get_action = Mock(
        return_value={"actions": np.zeros((16, 7)), "future_image_predictions": {"image": np.zeros((2, 2, 3), np.uint8)}, "value_prediction": 0.6}
    )
    return facade


@pytest.mark.parametrize("predict_future", [False, True])
def test_cosmos_policy_roundtrip(transport, make_server_and_client, raw_obs, facade, predict_future) -> None:
    facade._model_meta, facade._adapter = make_adapter("libero", "test", predict_future=predict_future)
    facade._predict_future = predict_future
    with make_server_and_client(facade, transport) as rpc_client:
        result = LiberoWAMClient(rpc_client).predict_result(raw_obs, {"mode": "eval"})
    assert result["actions"].shape == (16, 7)
    assert result["actions"].dtype == np.float32
    assert (result["future_observation"] is not None) == predict_future
    assert result["value"] == (0.6 if predict_future else None)
    args, kwargs = facade._get_action.call_args
    assert args[4] == "pick up the bowl"
    assert kwargs == {"seed": 1, "num_denoising_steps_action": 5, "generate_future_state_and_value_in_parallel": predict_future}
    received = args[3]
    np.testing.assert_array_equal(received["primary_image"][0, 0], [4, 5, 6])
    np.testing.assert_array_equal(received["wrist_image"][0, 0], [14, 15, 16])
    np.testing.assert_array_equal(raw_obs["agentview_image"][0, 0], [1, 2, 3])
    np.testing.assert_allclose(received["proprio"], [0.04, -0.04, 0.1, 0.2, 0.3, 0, 0, 0, -1])


def test_cosmos_rejects_wrong_image_resolution(raw_obs, facade):
    raw_obs["agentview_image"] = np.zeros((128, 128, 3), np.uint8)
    with pytest.raises(ValueError):
        facade.predict(libero_request(raw_obs))
    facade._get_action.assert_not_called()


def test_cached_only_worker_rejects_uncached_instruction(raw_obs, facade):
    facade._cached_instructions_only = True
    with pytest.raises(ValueError, match="precomputed T5"):
        facade.predict(libero_request(raw_obs))
    facade._get_action.assert_not_called()
