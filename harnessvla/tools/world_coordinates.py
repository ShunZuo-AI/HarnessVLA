# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""从已保存世界坐标图读取像素或区域的三维位置。"""

from __future__ import annotations
from typing import Annotated, Any
import numpy as np
from pydantic import Field
from harnessvla.session import EnvState
from harnessvla.tools.declare_planner_tools import ToolResult, tool, tool_error


def artifact_name(view: str, field: str) -> str:
    """返回视图和观测字段对应的产物文件名。"""
    suffix = {"rgb": ".png", "depth": ".npy", "world_xyz": ".npy", "camera_meta": ".json"}[field]
    return f"{view}_{field}{suffix}"


def load_world_xyz(env_state: EnvState, *, view: str, step: int | None) -> tuple[dict[str, Any] | None, np.ndarray | None, ToolResult | None]:
    """读取已保存世界坐标图，不渲染或访问环境。"""
    requested_step = -1 if step is None else int(step)
    try:
        record = env_state.get(requested_step)
    except Exception:
        return (None, None, tool_error("state_not_found", "The requested state artifact does not exist.", step=requested_step))
    state = record.state
    actual_step = record.step_idx
    views = state.get("artifacts", {})
    if view not in views:
        return (
            None,
            None,
            tool_error(
                "view_not_found",
                "The requested view is unavailable in this state.",
                view=view,
                available_views=sorted(views) if isinstance(views, dict) else [],
            ),
        )
    world_name = artifact_name(view, "world_xyz")
    if world_name not in record.artifacts:
        return (None, None, tool_error("world_xyz_not_found", "The requested view has no persisted world map.", view=view, step_idx=actual_step))
    try:
        world = env_state.load(world_name, step=actual_step)
    except Exception as error:
        return (None, None, tool_error("world_xyz_invalid", "The persisted world map cannot be read.", detail=str(error)))
    if world.ndim != 3 or world.shape[2] != 3:
        return (None, None, tool_error("world_xyz_shape", "A world map must have shape [H,W,3].", actual_shape=list(world.shape)))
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
    pixel_samples: list[dict[str, Any]] = []
    for row, col in pixels:
        if row < 0 or row >= height or col < 0 or col >= width:
            return tool_error(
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
        region = region[np.isfinite(region).all(axis=1)]
        finite_counts = np.full(3, len(region))
        if not len(region):
            return tool_error(
                "no_valid_world_points", "The requested pixel neighborhood has no finite xyz coordinate.", pixel=[row, col], neighborhood=neighborhood
            )
        xyz = np.median(region, axis=0)
        pixel_samples.append({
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
            "samples": pixel_samples,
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
        return tool_error(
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
        return tool_error("no_valid_world_points", "The requested region contains no finite world coordinates.", bbox=bbox)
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
