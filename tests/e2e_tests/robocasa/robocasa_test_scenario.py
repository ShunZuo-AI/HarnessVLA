# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""准备该仿真器端到端测试所需的任务、环境参数与资源。

Reusable RoboCasa GPU scenario phases for pytest."""

from __future__ import annotations
import os
from argparse import Namespace
from functools import cached_property
from pathlib import Path
from typing import Any
import numpy as np
from environments.simulation.robocasa.register_robot_environment import get_robot_spec
from tests.e2e_tests.environment_test_helpers import (
    ScriptedToolCall,
    array_summary,
    parse_runtime_args,
    prepare_suite,
    require_array,
    require_camera_meta,
    require_depth,
    require_rgb,
    run_scripted_policy_chain,
    runtime_phase,
    selected_cuda_ordinal,
    synthetic_rgb,
)

rldx_action_dims = {
    "action.end_effector_position": 3,
    "action.end_effector_rotation": 3,
    "action.gripper_close": 1,
    "action.base_motion": 4,
    "action.control_mode": 1,
}


def _runtime_args() -> Namespace:
    return parse_runtime_args(
        get_robot_spec(),
        [
            "--task-name",
            "OpenDrawer",
            "--split",
            "target",
            "--seed",
            "0",
            "--am-checkpoint",
            str(Path(required_env("RLDX_MODEL_PATH")).resolve()),
            "--cuda-device",
            str(selected_cuda_ordinal()),
        ],
    )


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def validate_raw_observation(observation: Any) -> dict[str, Any]:
    if not isinstance(observation, dict):
        raise RuntimeError("RoboCasa observation must be a mapping")
    required = ("robot0_gripper_qpos", "robot0_base_pos", "robot0_base_quat", "robot0_base_to_eef_pos", "robot0_base_to_eef_quat")
    summaries = {}
    for key in required:
        summaries[key] = array_summary(require_array(observation.get(key), key))
    return summaries


def capture_environment(output_dir: Path, args: Namespace) -> dict[str, Any]:
    robot_spec = get_robot_spec()
    with runtime_phase(robot_spec, args, output_dir / "env-capture", {"env"}) as runtime:
        environment = runtime["env_client"]
        raw_observation = environment.reset()
        raw_check = validate_raw_observation(raw_observation)
        cameras = {}
        for camera in ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"):
            cameras[camera] = require_rgb(environment.render_camera(camera, height=256, width=256), f"{camera}.rgb")
        rgb, depth = environment.render_camera("robot0_agentview_left", height=256, width=256, depth=True)
        rgb = require_rgb(rgb, "robot0_agentview_left.depth_rgb")
        depth = require_depth(depth, "robot0_agentview_left.depth", rgb)
        metadata = require_camera_meta(environment.get_camera_meta("robot0_agentview_left", height=256, width=256), "robot0_agentview_left.camera_meta")
        return {
            "status": "passed",
            "observation": raw_check,
            "cameras": {name: array_summary(image) for name, image in cameras.items()},
            "depth": array_summary(depth),
            "camera_meta_keys": sorted(metadata),
        }


def rldx_checks(output_dir: Path, args: Namespace) -> dict[str, Any]:
    robot_spec = get_robot_spec()
    with runtime_phase(robot_spec, args, output_dir / "rldx", {"vla"}) as runtime:
        client = runtime["vla_client"]
        modality = client.get_modality_config()
        frame_count = len(modality["video_delta_indices"])
        image = synthetic_rgb()
        video = np.repeat(image[None, None], frame_count, axis=1)
        observation = {
            "state.gripper_qpos": np.zeros((1, 1, 2), dtype=np.float32),
            "state.base_position": np.zeros((1, 1, 3), dtype=np.float32),
            "state.base_rotation": np.asarray([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "state.end_effector_position_relative": np.zeros((1, 1, 3), dtype=np.float32),
            "state.end_effector_rotation_relative": np.asarray([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "video.robot0_agentview_left": video,
            "video.robot0_agentview_right": video.copy(),
            "video.robot0_eye_in_hand": video.copy(),
            "annotation.human.task_description": ["Open the drawer"],
        }
        actions = client.predict(observation, {"reset_memory": [True]})

    if not isinstance(actions, dict):
        raise RuntimeError("RLDX actions must be a mapping")
    action_checks = {name: array_summary(require_array(actions.get(name), name, ndim=3, last_dim=dimension)) for name, dimension in rldx_action_dims.items()}
    return {"status": "passed", "video_delta_indices": modality["video_delta_indices"], "actions": action_checks}


def _policy_chain(output_dir: Path, args: Namespace) -> dict[str, Any]:
    return run_scripted_policy_chain(
        robot="robocasa",
        robot_argv=[
            "--task-name",
            args.task_name,
            "--split",
            args.split,
            "--seed",
            str(args.seed),
            "--am-checkpoint",
            args.vla_model_path,
            "--env-cuda-device",
            str(args.cuda_device),
            "--vla-cuda-device",
            str(args.cuda_device),
        ],
        output_dir=output_dir / "policy-chain",
        action=ScriptedToolCall("rldx_skill", {"max_chunks": 1, "n_action_steps": 1, "prompt": "Open the drawer", "force_reset": True}),
        action_count_field="steps_applied",
    )


class RoboCasaScenario:
    """在 RoboCasa 测试会话中缓存组件结果。"""

    def __init__(self, output_dir: Path) -> None:
        self.args = _runtime_args()
        self.output_dir = prepare_suite(
            output_dir=output_dir,
            stack="robocasa",
            extra="robocasa",
            details={
                "task": {"task_name": self.args.task_name, "split": self.args.split, "seed": self.args.seed},
                "resources": {"rldx_model": self.args.vla_model_path, "robocasa_assets": str(Path(required_env("ROBOCASA_ASSETS_PATH")).resolve())},
            },
        )

    @cached_property
    def environment(self) -> dict[str, Any]:
        return capture_environment(self.output_dir, self.args)

    @cached_property
    def rldx(self) -> dict[str, Any]:
        return rldx_checks(self.output_dir, self.args)

    @cached_property
    def policy_chain(self) -> dict[str, Any]:
        return _policy_chain(self.output_dir, self.args)
