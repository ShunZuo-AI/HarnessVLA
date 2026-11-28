# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""根据平台组装 uniwam 的观测编码器和动作解码器。"""

from functools import partial
from environments.simulation.robotwin.planner_tools.robot_action_format import robotwin_qpos
from harnessvla.robots.components.am_contracts import WAMModelMeta
from harnessvla.robots.components.am_facade_base import WAMAdapter, WAMAdapterSpec
from harnessvla.robots.components.uniwam import HISTORY_LENGTH, USES_SESSIONS, action_chunk_size
from harnessvla.robots.components.uniwam.adapter.decode_model_actions import decode_robotwin
from harnessvla.robots.components.uniwam.adapter.encode_model_observations import encode_robotwin

ADAPTERS = {
    "robotwin": WAMAdapterSpec(
        encode_robotwin,
        decode_robotwin,
        partial(
            WAMModelMeta,
            control=robotwin_qpos,
            camera_roles=("head", "left_wrist", "right_wrist"),
            state_schema={"joint_targets": 14},
            joint_target_history_shape=(HISTORY_LENGTH, 14),
        ),
    )
}


def make_adapter(platform: str, checkpoint: str) -> tuple[WAMModelMeta, WAMAdapter]:
    """声明固定历史长度策略的权重契约。"""
    adapter_spec = ADAPTERS[platform]
    return adapter_spec.model_meta(
        backend="uniwam", checkpoint=checkpoint, chunk_size=action_chunk_size, uses_sessions=USES_SESSIONS, prediction_timeout_s=600.0
    ), (adapter_spec.encode, adapter_spec.decode)
