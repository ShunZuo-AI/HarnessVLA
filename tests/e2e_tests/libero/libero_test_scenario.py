# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""准备该仿真器端到端测试所需的任务、环境参数与资源。

Reusable LIBERO GPU scenario phases for pytest."""

from __future__ import annotations
import os
from argparse import Namespace
from functools import cached_property
from pathlib import Path
from typing import Any
import numpy as np
from environments.simulation.libero.register_robot_environment import get_robot_spec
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

variant_config = {
    "standard": {"extra": "libero", "suite": "libero_object", "task": 0, "asset_env": "LIBERO_ASSET_PATH"},
    "pro": {"extra": "libero-pro", "suite": "libero_object_swap", "task": 2, "asset_env": "LIBERO_PRO_ASSET_PATH"},
    "plus": {"extra": "libero-plus", "suite": "libero_object", "task": 0, "asset_env": "LIBERO_PLUS_ASSET_PATH"},
}


def _runtime_args(variant: str) -> Namespace:
    config = variant_config[variant]
    return parse_runtime_args(
        get_robot_spec(),
        [
            "--suite",
            config["suite"],
            "--task",
            str(config["task"]),
            "--seed",
            "0",
            "--max-episode-steps",
            "32",
            "--libero-type",
            variant,
            "--cuda-device",
            str(selected_cuda_ordinal()),
        ],
    )


def _validate_observation(observation: Any) -> dict[str, Any]:
    if not isinstance(observation, dict):
        raise RuntimeError("LIBERO observation must be a mapping")
    main = require_rgb(observation.get("main_images"), "main_images")
    states = require_array(observation.get("states"), "states", ndim=1)
    task = observation.get("task_descriptions")
    if not isinstance(task, str) or not task.strip():
        raise RuntimeError("task_descriptions must be a non-empty string")
    return {"main_images": array_summary(main), "states": array_summary(states), "task_description": task}


def capture_environment(output_dir: Path, args: Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    robot_spec = get_robot_spec()
    with runtime_phase(robot_spec, args, output_dir / "env-capture", {"env"}) as runtime:
        environment = runtime["env"]
        observation, _ = environment.reset()
        observation_check = _validate_observation(observation)
        rgb, depth = environment.render_camera("agentview", height=256, width=256, depth=True)
        rgb = require_rgb(rgb, "agentview.rgb")
        depth = require_depth(depth, "agentview.depth", rgb)
        metadata = require_camera_meta(environment.get_camera_meta("agentview", height=256, width=256), "agentview.camera_meta")
        return observation, {
            "status": "passed",
            "observation": observation_check,
            "rgb": array_summary(rgb),
            "depth": array_summary(depth),
            "camera_meta_keys": sorted(metadata),
        }


def _environment_action(output_dir: Path, args: Namespace) -> dict[str, Any]:
    robot_spec = get_robot_spec()
    with runtime_phase(robot_spec, args, output_dir / "env-action", {"env"}) as runtime:
        environment = runtime["env"]
        environment.reset()
        next_observation, *_ = environment.step(np.zeros(7, dtype=np.float32))
        next_check = _validate_observation(next_observation)
    return {"status": "passed", "action_shape": [7], "next_observation": next_check}


def move_to_yaw_check(output_dir: Path, args: Namespace) -> dict[str, Any]:
    from scipy.spatial.transform import Rotation
    from environments.simulation.libero.planner_tools.arm_actions_and_observations import LiberoPrimitives

    def yaw(quaternion):
        matrix = Rotation.from_quat(quaternion).as_matrix()
        return float(np.arctan2(matrix[1, 0], matrix[0, 0]))

    robot_spec = get_robot_spec()
    with runtime_phase(robot_spec, args, output_dir / "move-to-yaw", {"env"}) as runtime:
        env = runtime["env"]
        primitives = LiberoPrimitives(env=env, model=None, sam3_client=None, check_cancelled=lambda: None)
        observation, _ = primitives.reset()
        target_xyz = np.asarray(observation["states"][:3], dtype=np.float32)
        initial_yaw = yaw(env.raw_obs()["robot0_eef_quat"])
        target_yaw = (initial_yaw + 0.6 + np.pi) % (2 * np.pi) - np.pi
        result = primitives.move_to(target_xyz.tolist(), target_yaw=target_yaw, gripper=1).data
        final_yaw = yaw(env.raw_obs()["robot0_eef_quat"])
        error = (target_yaw - final_yaw + np.pi) % (2 * np.pi) - np.pi
        if abs(error) >= 0.02 or result["final_dist_m"] >= 0.012:
            raise RuntimeError(f"move_to did not reach its position/yaw target: {result}")
    return {
        "status": "passed",
        "initial_yaw": initial_yaw,
        "target_yaw": target_yaw,
        "final_yaw": final_yaw,
        "yaw_error_rad": error,
        "position_error_m": result["final_dist_m"],
    }


def predict_pi05(output_dir: Path, args: Namespace, observation: dict[str, Any]) -> np.ndarray:
    robot_spec = get_robot_spec()
    with runtime_phase(robot_spec, args, output_dir, {"vla"}) as runtime:
        model = runtime["model"]
        actions = model.predict(observation, options={"mode": "eval"})
    return require_array(actions, "Pi0.5 chain actions", ndim=2, last_dim=7)


def pi05_checks(output_dir: Path, args: Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    image = synthetic_rgb()
    observation: dict[str, Any] = {
        "main_images": image,
        "wrist_images": image.copy(),
        "states": np.zeros(8, dtype=np.float32),
        "task_descriptions": ("pick up the alphabet soup and place it in the basket"),
    }
    actions = predict_pi05(output_dir / "pi05", args, observation)
    return actions, {
        "status": "passed",
        "input": {
            "main_images": array_summary(observation["main_images"]),
            "wrist_images": array_summary(observation["wrist_images"]),
            "states": array_summary(observation["states"]),
            "task_description": observation["task_descriptions"],
        },
        "action": array_summary(actions),
    }


def sam3_check(output_dir: Path, args: Namespace) -> dict[str, Any]:
    robot_spec = get_robot_spec()
    with runtime_phase(robot_spec, args, output_dir / "sam3", {"sam3"}) as runtime:
        image = synthetic_rgb()
        result = runtime["sam3_client"].segment(image, point=[128, 128], min_score=0.0)
        if not result.found or result.mask is None or not result.mask.any():
            raise RuntimeError(f"SAM3 returned no usable mask: {result.reason}")
        mask = require_array(result.mask, "SAM3 mask", ndim=2)
        if mask.shape != image.shape[:2]:
            raise RuntimeError(f"SAM3 mask shape {mask.shape} does not match {image.shape[:2]}")
        return {"status": "passed", "mask": array_summary(mask), "mask_pixels": int(mask.sum()), "score": result.score}


def _policy_chain(output_dir: Path, args: Namespace) -> dict[str, Any]:
    return run_scripted_policy_chain(
        robot="libero",
        robot_argv=[
            "--suite",
            args.suite,
            "--task",
            str(args.task),
            "--seed",
            str(args.seed),
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--libero-type",
            args.libero_type,
            "--env-cuda-device",
            str(args.cuda_device),
            "--vla-cuda-device",
            str(args.cuda_device),
            "--sam3-cuda-device",
            str(args.cuda_device),
        ],
        output_dir=output_dir / "policy-chain",
        action=ScriptedToolCall("pi0_doubled", {"prompt": "perform one bounded action chunk for the current task", "max_chunks": 1}),
        action_count_field="chunks_used",
    )


class LiberoScenario:
    """在 LIBERO 测试会话中缓存组件结果。"""

    def __init__(self, variant: str, output_dir: Path) -> None:
        if variant not in variant_config:
            raise ValueError(f"unknown LIBERO variant: {variant}")
        self.variant = variant
        self.args = _runtime_args(variant)
        config = variant_config[variant]
        self.output_dir = prepare_suite(
            output_dir=output_dir,
            stack=f"libero-{variant}",
            extra=config["extra"],
            details={
                "task": {"suite": self.args.suite, "task": self.args.task, "seed": self.args.seed},
                "resources": {
                    "simulator_assets": str(Path(os.environ[config["asset_env"]]).resolve()),
                    "pi05_checkpoint": str(Path(os.environ["PI05_CHECKPOINT_PATH"]).resolve()),
                    "sam3_checkpoint": str(Path(os.environ["SAM3_CHECKPOINT_PATH"]).resolve()),
                },
            },
        )

    @cached_property
    def environment(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return capture_environment(self.output_dir, self.args)

    @cached_property
    def environment_action(self) -> dict[str, Any]:
        return _environment_action(self.output_dir, self.args)

    @cached_property
    def move_to_yaw(self) -> dict[str, Any]:
        return move_to_yaw_check(self.output_dir, self.args)

    @cached_property
    def pi05(self) -> tuple[np.ndarray, dict[str, Any]]:
        return pi05_checks(self.output_dir, self.args)

    @cached_property
    def sam3(self) -> dict[str, Any]:
        return sam3_check(self.output_dir, self.args)

    @cached_property
    def policy_chain(self) -> dict[str, Any]:
        return _policy_chain(self.output_dir, self.args)
