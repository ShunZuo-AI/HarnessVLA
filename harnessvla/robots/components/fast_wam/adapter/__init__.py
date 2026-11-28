# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""根据平台组装 fast_wam 的观测编码器和动作解码器。"""

from functools import partial
from typing import Any
from environments.simulation.libero.planner_tools.robot_action_format import libero_osc
from environments.simulation.robotwin.planner_tools.robot_action_format import robotwin_qpos
from environments.simulation.robotwin.robot_observations.read_robot_observation import robotwin_cameras
from harnessvla.robots.components.am_contracts import WAMModelMeta
from harnessvla.robots.components.am_facade_base import WAMAdapter, WAMAdapterSpec
from harnessvla.robots.components.fast_wam import USES_SESSIONS
from harnessvla.robots.components.fast_wam.adapter.decode_model_actions import decode_libero, decode_robotwin
from harnessvla.robots.components.fast_wam.adapter.encode_model_observations import encode_libero, encode_robotwin


def libero_model_meta(*, processor: Any, **common: Any) -> WAMModelMeta:
    if processor.num_output_cameras not in (1, 2):
        raise ValueError("Fast-WAM LIBERO supports one or two cameras")
    return WAMModelMeta(
        control=libero_osc,
        camera_roles=("primary", "wrist")[: processor.num_output_cameras],
        state_schema={"eef_position": 3, "eef_quaternion_xyzw": 4, "gripper_qpos": 2},
        **common,
    )


def robotwin_model_meta(*, processor: Any, **common: Any) -> WAMModelMeta:
    return WAMModelMeta(control=robotwin_qpos, camera_roles=robotwin_cameras, state_schema={"joint_targets": 14}, **common)


ADAPTERS = {
    "libero": WAMAdapterSpec(encode_libero, decode_libero, libero_model_meta),
    "robotwin": WAMAdapterSpec(encode_robotwin, decode_robotwin, robotwin_model_meta),
}


def make_adapter(
    platform: str, checkpoint: str, *, model: Any, processor: Any = None, config: Any = None, prompt_template: str = "{task}"
) -> tuple[WAMModelMeta, WAMAdapter]:
    """绑定权重预处理与受支持的动作前缀。"""
    if platform not in ADAPTERS:
        raise ValueError(f"unsupported Fast-WAM platform: {platform!r}")
    spec = ADAPTERS[platform]
    if platform == "libero":
        processor = model.processor
        action_horizon = model.policy_cfg.action_horizon
        execute_steps = model.policy_cfg.num_action_chunks
        adapter = (partial(spec.encode, processor=processor), spec.decode)
    else:
        action_horizon = config.action_horizon
        execute_steps = config.execute_steps
        if tuple(config.video_size) != (384, 320) or config.concat != "robotwin" or processor.num_output_cameras != 3:
            raise ValueError("RoboTwin requires three cameras in the [384,320] robotwin layout")
        if config.get("binarize_gripper", False):
            raise ValueError("RoboTwin qpos does not use LIBERO gripper binarization")
        state_metadata = processor.shape_meta["state"]
        action_metadata = processor.shape_meta["action"]
        if len(state_metadata) != 1 or len(action_metadata) != 1:
            raise ValueError("Fast-WAM requires one merged state key and action key")
        adapter = (
            partial(
                spec.encode,
                processor=processor,
                state_key=state_metadata[0]["key"],
                device=model.device,
                dtype=model.torch_dtype,
                prompt_template=prompt_template,
            ),
            partial(
                spec.decode,
                normalizer=processor.normalizer.normalizers["action"][action_metadata[0]["key"]],
                horizon=action_horizon,
                execute_steps=execute_steps,
            ),
        )
    if type(action_horizon) is not int or type(execute_steps) is not int or not 0 < execute_steps <= action_horizon:
        raise ValueError("Fast-WAM requires 0 < execute_steps <= action_horizon (integers)")
    model_metadata = spec.model_meta(
        processor=processor,
        backend="fast_wam",
        checkpoint=checkpoint,
        chunk_size=execute_steps,
        uses_sessions=USES_SESSIONS,
        returns_future_observation=False,
        returns_value=False,
        metadata={"prediction_horizon": action_horizon},
    )
    return model_metadata, adapter
