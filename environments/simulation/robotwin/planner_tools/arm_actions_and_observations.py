# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，定义此机器人的工具参数、处理函数和观测产物保存方式。"""

from __future__ import annotations
from typing import Annotated, Any
import numpy as np
from pydantic import Field
from harnessvla.session import EnvState, StepRecord
from harnessvla.tools import ToolResult
from harnessvla.tools.declare_planner_tools import tool


def build_tool_error(code: str, message: str, **details: Any) -> ToolResult:
    return ToolResult(data={"error": {"code": code, "message": message, **details}, "success": False})


def camera_artifact_filename(view: str, field: str) -> str:
    suffix = {"rgb": ".png", "depth": ".npy", "world_xyz": ".npy", "camera_meta": ".json"}[field]
    return f"{view}_{field}{suffix}"


def load_world_xyz(env_state: EnvState, *, view: str, step: int | None) -> tuple[dict[str, Any] | None, np.ndarray | None, ToolResult | None]:
    """读取已保存的可见世界坐标图，不访问环境。"""
    requested_step = -1 if step is None else int(step)
    try:
        record = env_state.get(requested_step)
    except Exception:
        return (None, None, build_tool_error("state_not_found", "The requested RoboTwin state artifact does not exist.", step=requested_step))
    state = record.state
    actual_step = record.step_idx
    views = state.get("artifacts", {})
    if view not in views:
        return (
            None,
            None,
            build_tool_error(
                "view_not_found",
                "The requested view is unavailable in this state.",
                view=view,
                available_views=sorted(views) if isinstance(views, dict) else [],
            ),
        )
    world_name = camera_artifact_filename(view, "world_xyz")
    if world_name not in record.artifacts:
        return (None, None, build_tool_error("world_xyz_not_found", "The requested view has no persisted world map.", view=view, step_idx=actual_step))
    try:
        world = env_state.load(world_name, step=actual_step)
    except Exception as error:
        return (None, None, build_tool_error("world_xyz_invalid", "The persisted world map cannot be read.", detail=str(error)))
    if world.ndim != 3 or world.shape[2] != 3:
        return (None, None, build_tool_error("world_xyz_shape", "A RoboTwin world map must have shape [H,W,3].", actual_shape=list(world.shape)))
    return state, np.asarray(world), None


@tool(readonly=True, exclude=("env_state",))
def sample_world_xyz(
    env_state: EnvState,
    *,
    view: str,
    pixels: Annotated[list[Annotated[list[int], Field(min_length=2, max_length=2)]], Field(min_length=1, max_length=256)],
    step: int | None = None,
    neighborhood: Annotated[int, Field(ge=0, le=32, json_schema_extra={"default": 1})] = 1,
) -> ToolResult:
    """Read persisted same-frame world xyz around [row,col] pixels. The view is also the pixel coordinate space: use the exact view whose RGB supplied the pixels. The current state's view_specs gives each view's [height,width]. This is read-only and does not render or move the robot.

    Args:
        view: Artifact view and pixel coordinate space. It must match the RGB image used to choose pixels.
    """
    state, world, error = load_world_xyz(env_state, view=view, step=step)
    if error is not None:
        return error
    assert state is not None and world is not None
    height, width = world.shape[:2]
    samples: list[dict[str, Any]] = []
    for row, col in pixels:
        if row < 0 or row >= height or col < 0 or col >= width:
            return build_tool_error(
                "pixel_out_of_bounds",
                "The pixel is outside this view's world map. Use the exact "
                "artifact view whose RGB supplied the pixel; do not reuse "
                "high-resolution pixels with a base-resolution view.",
                pixel=[row, col],
                shape=[height, width],
                view=view,
                coordinate_space=view,
                valid_row_range=[0, height - 1],
                valid_col_range=[0, width - 1],
            )
        row_start = max(0, row - neighborhood)
        row_end = min(height, row + neighborhood + 1)
        col_start = max(0, col - neighborhood)
        col_end = min(width, col + neighborhood + 1)
        region = world[row_start:row_end, col_start:col_end].reshape(-1, 3)
        finite_counts = np.isfinite(region).sum(axis=0)
        if np.any(finite_counts == 0):
            return build_tool_error(
                "no_valid_world_points", "The requested pixel neighborhood has no finite xyz coordinate.", pixel=[row, col], neighborhood=neighborhood
            )
        xyz = np.nanmedian(region, axis=0)
        samples.append({
            "pixel": [row, col],
            "valid": True,
            "xyz": xyz.tolist(),
            "valid_points": int(np.isfinite(region).all(axis=1).sum()),
            "valid_coordinates": finite_counts.tolist(),
        })
    return ToolResult(
        data={
            "success": True,
            "step_idx": state["step_idx"],
            "view": view,
            "coordinate_space": view,
            "image_shape": [height, width],
            "pixel_order": "row_col",
            "coordinate_order": "xyz",
            "frame": "world",
            "unit": "metre",
            "neighborhood": neighborhood,
            "samples": samples,
        }
    )


@tool(readonly=True, exclude=("env_state",))
def query_world_map(
    env_state: EnvState,
    *,
    view: str,
    bbox: Annotated[list[int], Field(min_length=4, max_length=4)],
    step: int | None = None,
    max_points: Annotated[int, Field(ge=1, le=4096, json_schema_extra={"default": 256})] = 256,
) -> ToolResult:
    """Read deterministic world-xyz samples from a half-open [row_start,col_start,row_end,col_end] region. The view is also the bbox coordinate space and must match the source RGB artifact; view_specs gives [height,width]. This is read-only.

    Args:
        view: Artifact view and bbox coordinate space. It must match the RGB image used to choose the bbox.
    """
    state, world, error = load_world_xyz(env_state, view=view, step=step)
    if error is not None:
        return error
    assert state is not None and world is not None
    row_start, col_start, row_end, col_end = bbox
    height, width = world.shape[:2]
    if not (0 <= row_start < row_end <= height and 0 <= col_start < col_end <= width):
        return build_tool_error(
            "bbox_out_of_bounds",
            "bbox must be a non-empty half-open region inside this view's world map. Use the exact artifact view whose RGB supplied the bbox coordinates.",
            bbox=bbox,
            shape=[height, width],
            view=view,
            coordinate_space=view,
            valid_bbox=[0, 0, height, width],
        )
    region = world[row_start:row_end, col_start:col_end]
    valid_mask = np.isfinite(region).all(axis=2)
    local_rows, local_cols = np.nonzero(valid_mask)
    if not len(local_rows):
        return build_tool_error("no_valid_world_points", "The requested region contains no finite world coordinates.", bbox=bbox)
    xyz = region[local_rows, local_cols]
    if len(xyz) > max_points:
        indices = np.linspace(0, len(xyz) - 1, max_points).astype(int)
    else:
        indices = np.arange(len(xyz))
    points = [{"pixel": [int(row_start + local_rows[index]), int(col_start + local_cols[index])], "xyz": xyz[index].tolist()} for index in indices]
    return ToolResult(
        data={
            "success": True,
            "step_idx": state["step_idx"],
            "view": view,
            "coordinate_space": view,
            "image_shape": [height, width],
            "bbox": [row_start, col_start, row_end, col_end],
            "bbox_interval": "half_open",
            "pixel_order": "row_col",
            "coordinate_order": "xyz",
            "frame": "world",
            "unit": "metre",
            "valid_points": int(len(xyz)),
            "returned_points": len(points),
            "xyz_min": np.min(xyz, axis=0).tolist(),
            "xyz_max": np.max(xyz, axis=0).tolist(),
            "xyz_median": np.median(xyz, axis=0).tolist(),
            "points": points,
        }
    )


def dump_observation(observation: dict[str, Any], *, env_state: EnvState, status: dict[str, Any], log: dict[str, Any] | None) -> StepRecord:
    """保存代理可见观测，不记录仿真器真值。"""
    step_idx = 0 if env_state.latest_step is None else env_state.latest_step + 1
    paths: dict[str, dict[str, str]] = {}
    view_specs: dict[str, dict[str, Any]] = {}
    for view_name, view in observation["views"].items():
        view_paths: dict[str, str] = {}
        if "rgb" in view:
            name = camera_artifact_filename(view_name, "rgb")
            view_paths["rgb"] = str(env_state.artifact_path(name, step=step_idx))
        for field in ("depth", "world_xyz"):
            if field in view:
                name = camera_artifact_filename(view_name, field)
                view_paths[field] = str(env_state.artifact_path(name, step=step_idx))
        if "camera_meta" in view:
            name = camera_artifact_filename(view_name, "camera_meta")
            view_paths["camera_meta"] = str(env_state.artifact_path(name, step=step_idx))
        paths[view_name] = view_paths
        shape_source = next((np.asarray(view[field]) for field in ("rgb", "world_xyz", "depth") if field in view), None)
        if not (shape_source is not None and shape_source.ndim >= 2):
            continue
        view_specs[view_name] = {
            "coordinate_space": view_name,
            "image_shape": [int(shape_source.shape[0]), int(shape_source.shape[1])],
            "pixel_order": "row_col",
        }

    state = {
        "step_idx": step_idx,
        "task_name": observation["task_name"],
        "task_language": observation["task_language"],
        "robot_state": observation["robot_state"],
        "episode_status": status,
        "artifacts": paths,
        "view_specs": view_specs,
        "log": log,
    }
    eval_success = status.get("eval_success") is True
    with env_state.record_step(
        state=state,
        terminated=eval_success,
        truncated=False,
        command=(log or {}).get("command"),
        result=(log or {}).get("result"),
        elapsed_s=(log or {}).get("elapsed_s"),
        extras={"task_language": observation.get("task_language")},
    ) as recorded_step:
        for view_name, view in observation["views"].items():
            for field in ("rgb", "depth", "world_xyz", "camera_meta"):
                if field not in view:
                    continue
                env_state.save(camera_artifact_filename(view_name, field), view[field], step=recorded_step)
    return env_state.get(step_idx)


@tool(readonly=True, exclude=("state",))
def view_env_state(step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1, *, state: EnvState) -> ToolResult:
    """Read one EnvState step and its synchronized RoboTwin observation artifacts. Step -1 selects the latest entry. Embeds the head, left wrist, and right wrist RGB images when available.

    Args:
        step: Step number; 0 = initial, -1 = latest.
    """
    images: list[bytes] = []
    try:
        record = state.get(step)
    except Exception as error:
        return ToolResult(data={"error": f"state step not available: {error}"})
    result: dict[str, Any] = {
        "step": record.step_idx,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "state": record.state,
        "artifacts": sorted(record.artifacts),
        "task_language": record.extras.get("task_language"),
    }
    result["log"] = {"command": record.command, "result": record.result, "elapsed_s": record.elapsed_s}
    for view in ("head", "left_wrist", "right_wrist"):
        name = camera_artifact_filename(view, "rgb")
        if name in record.artifacts:
            try:
                images.append(state.load_bytes(name, step=record.step_idx))
            except FileNotFoundError:
                pass
    return ToolResult(data=result, images=images)
