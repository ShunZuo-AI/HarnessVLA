# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""根据平台组装 cosmos_policy 的观测编码器和动作解码器。"""

from functools import partial
from environments.simulation.libero.planner_tools.robot_action_format import libero_osc
from harnessvla.robots.components.am_contracts import WAMModelMeta
from harnessvla.robots.components.am_facade_base import WAMAdapter, WAMAdapterSpec
from harnessvla.robots.components.cosmos_policy import USES_SESSIONS
from harnessvla.robots.components.cosmos_policy.adapter.decode_model_actions import decode_libero
from harnessvla.robots.components.cosmos_policy.adapter.encode_model_observations import STATE_SCHEMA, encode_libero

ADAPTERS = {
    "libero": WAMAdapterSpec(
        encode_libero, decode_libero, partial(WAMModelMeta, control=libero_osc, camera_roles=("primary", "wrist"), state_schema=STATE_SCHEMA)
    )
}


def make_adapter(platform: str, checkpoint: str, *, predict_future: bool = False) -> tuple[WAMModelMeta, WAMAdapter]:
    """选择受支持的权重契约及编码解码器。"""
    if platform not in ADAPTERS:
        raise ValueError(f"unsupported Cosmos Policy platform: {platform!r}")
    spec = ADAPTERS[platform]
    model_metadata = spec.model_meta(
        backend="cosmos_policy",
        checkpoint=checkpoint,
        chunk_size=16,
        uses_sessions=USES_SESSIONS,
        returns_future_observation=predict_future,
        returns_value=predict_future,
        metadata={},
    )
    return model_metadata, (spec.encode, partial(spec.decode, predict_future=predict_future))
