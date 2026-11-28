# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""记录双臂状态、相机图像及其对应的动作结果。"""

from __future__ import annotations
from typing import TYPE_CHECKING, Annotated, Any
import numpy as np
from pydantic import Field
from harnessvla.session import EnvState, StepRecord
from harnessvla.tools import ToolResult, tool

if TYPE_CHECKING:
    from environments.real_world.dual_franka.planner_tools.arm_actions_and_observations import DualFrankaPrimitives


def camera_view_name(raw_key: Any) -> str | None:
    key = str(raw_key or "")
    if key.endswith("_rgb"):
        key = key[: -len("_rgb")]
    if key.endswith("_0"):
        key = key[: -len("_0")]
    return key or None


def planner_camera_views(meta: dict[str, Any] | None) -> dict[str, list[str]]:
    agent_observation = (meta or {}).get("agent_observation")
    if not isinstance(agent_observation, dict):
        agent_observation = {}
    inline = agent_observation.get("inline_cameras", ["d455"])
    auxiliary = agent_observation.get("auxiliary_cameras", ["left_wrist", "base", "right_wrist"])
    return {
        "inline_cameras": [str(item) for item in inline if isinstance(item, str)],
        "auxiliary_cameras": [str(item) for item in auxiliary if isinstance(item, str)],
    }


def dump_state(
    primitives: DualFrankaPrimitives, state: EnvState, *, command: dict[str, Any] | None, result: dict[str, Any] | None, elapsed_s: float | None
) -> StepRecord:
    """采集双臂状态和同步相机图像。"""
    observation = primitives.env.get_observation()
    robot_state = primitives.env.get_robot_state()
    camera_meta = primitives.env.get_camera_meta()
    with state.record_step(state=robot_state, command=command, result=result, elapsed_s=elapsed_s) as step:
        raw_frames = observation.get("raw_camera_frames") or {}
        raw_depths = observation.get("raw_camera_depths") or {}
        observation_map = camera_meta.get("observation_camera_map", {}) if isinstance(camera_meta, dict) else {}
        projection_views = camera_meta.get("projection_views", {}) if isinstance(camera_meta, dict) else {}
        main_image = observation.get("main_images")
        if main_image is not None:
            main_alias = camera_view_name(observation_map.get("main")) or "left_wrist"
            state.save(f"{main_alias}.png", np.asarray(main_image), step=step)
        extra_images = observation.get("extra_view_images")
        if extra_images is not None:
            extra_array = np.asarray(extra_images)
            if extra_array.ndim == 5:
                extra_array = extra_array[0]
            if extra_array.ndim == 4:
                for index, image in enumerate(extra_array):
                    raw_key = observation_map.get(f"extra_{index}")
                    alias = camera_view_name(raw_key) or f"extra_{index}"
                    state.save(f"{alias}.png", np.asarray(image), step=step)
        for raw_key, image in raw_frames.items():
            alias = camera_view_name(raw_key)
            if alias:
                state.save(f"{alias}.png", np.asarray(image), step=step)
        main_depth = observation.get("main_depths")
        if main_depth is not None:
            main_alias = camera_view_name(observation_map.get("main")) or "left_wrist"
            state.save(f"{main_alias}_depth.npy", np.asarray(main_depth), step=step)
        extra_depths = observation.get("extra_view_depths")
        if extra_depths is not None:
            depth_array = np.asarray(extra_depths)
            if depth_array.ndim == 4 and depth_array.shape[0] == 1:
                depth_array = depth_array[0]
            if depth_array.ndim == 3:
                for index, depth in enumerate(depth_array):
                    raw_key = observation_map.get(f"extra_{index}")
                    alias = camera_view_name(raw_key) or f"extra_{index}"
                    state.save(f"{alias}_depth.npy", np.asarray(depth), step=step)
        for raw_key, depth in raw_depths.items():
            alias = camera_view_name(raw_key)
            if alias:
                state.save(f"{alias}_depth.npy", np.asarray(depth), step=step)
        for alias in projection_views:
            image = observation.get(f"{alias}_images")
            if image is not None:
                state.save(f"{alias}.png", np.asarray(image), step=step)
            depth = observation.get(f"{alias}_depths")
            if depth is not None:
                state.save(f"{alias}_depth.npy", np.asarray(depth), step=step)
        for key, value in observation.items():
            if isinstance(key, str) and key.endswith("_images"):
                alias = key[: -len("_images")]
                if alias and alias not in {"main", "extra_view", "raw_camera"}:
                    state.save(f"{alias}.png", np.asarray(value), step=step)
            if isinstance(key, str) and key.endswith("_depths"):
                alias = key[: -len("_depths")]
                if alias and alias not in {"main", "extra_view", "raw_camera"}:
                    state.save(f"{alias}_depth.npy", np.asarray(value), step=step)
        if camera_meta is not None:
            state.save("camera_meta.json", camera_meta, step=step)
    return state.get(step)


@tool(readonly=True, exclude=("state",))
def view_env_state(step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1, *, state: EnvState) -> ToolResult:
    """Read a dual-Franka state snapshot. Configured inline camera views are returned directly; other available views are returned as artifact paths; use read_image to inspect these artifacts."""
    images: list[bytes] = []
    record = state.get(step)
    output = record.to_blob()
    output["images"] = []
    output["artifact_images"] = []
    metadata = state.load("camera_meta.json", step=record.step_idx) if state.exists("camera_meta.json", step=record.step_idx) else {}
    policy = planner_camera_views(metadata if isinstance(metadata, dict) else {})
    available_views = sorted(
        artifact.removesuffix(".png")
        for artifact in record.artifacts
        if artifact.endswith(".png") and "_segment_overlay_" not in artifact and "_back_project_" not in artifact
    )
    output["available_camera_views"] = available_views
    output["agent_observation"] = policy
    for view in available_views:
        artifact = f"{view}.png"
        output[f"image_{view}_path"] = str(state.artifact_path(artifact, step=record.step_idx))
        output["artifact_images"].append(view)
    for index, view in enumerate(policy["inline_cameras"]):
        artifact = f"{view}.png"
        if index >= 4 or not state.exists(artifact, step=record.step_idx):
            continue
        images.append(state.load_bytes(artifact, step=record.step_idx))
        output["images"].append(view)
    output["image_block_order"] = list(output["images"])
    return ToolResult(data=output, images=images)
