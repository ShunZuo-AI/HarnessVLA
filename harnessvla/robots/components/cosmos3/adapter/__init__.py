# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""根据平台组装 cosmos3 的观测编码器和动作解码器。"""

from functools import partial
from typing import Any
from environments.simulation.libero.planner_tools.robot_action_format import libero_osc
from harnessvla.robots.components.am_contracts import WAMModelMeta
from harnessvla.robots.components.am_facade_base import WAMAdapter, WAMAdapterSpec
from harnessvla.robots.components.cosmos3 import USES_SESSIONS
from harnessvla.robots.components.cosmos3.adapter.decode_model_actions import decode_libero
from harnessvla.robots.components.cosmos3.adapter.encode_model_observations import encode_libero

ADAPTERS = {
    "libero": WAMAdapterSpec(encode_libero, decode_libero, partial(WAMModelMeta, control=libero_osc, camera_roles=("primary", "wrist"), state_schema={}))
}


def make_adapter(platform: str, checkpoint: str, *, policy: Any) -> tuple[WAMModelMeta, WAMAdapter]:
    """为所选平台绑定 RLinf 观测适配器。"""
    spec = ADAPTERS[platform]
    metadata = spec.model_meta(
        backend="cosmos3",
        checkpoint=checkpoint,
        chunk_size=int(policy.model_cfg.num_action_chunks),
        uses_sessions=USES_SESSIONS,
        returns_future_observation=False,
        returns_value=False,
    )
    return metadata, (partial(spec.encode, policy=policy), partial(spec.decode, policy=policy))
