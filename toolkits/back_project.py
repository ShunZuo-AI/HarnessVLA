# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""利用相机标定和深度，将选定像素或区域反投影到三维表面。"""

from typing import Annotated, Any
import numpy as np
from pydantic import Field
from harnessvla.tools import ToolResult, tool
from toolkits.camera_observation_types import GeometryObservation, ImageSelection, ObservationProvider


@tool(readonly=True, exclude=("observations",))
def back_project(
    camera: Annotated[str, Field(min_length=1, max_length=128)],
    selection: ImageSelection,
    step: Annotated[int, Field(ge=-1)] = -1,
    *,
    observations: ObservationProvider,
) -> ToolResult:
    """Sample world surface coordinates in metres from image pixels.

    Use full-frame image_shape [height,width] with points_rc or half-open box_rc.
    height_m filters along the world up axis; invalid points remain null.
    Returned pixels use the native image. Verify the target in current images.
    """
    try:
        selection = ImageSelection.model_validate(selection)
        observation = observations.get_observation(camera=camera, step=step)
        if observation.camera != camera or (step >= 0 and observation.step != step):
            raise ValueError("Provider returned a different camera or step.")
        data = measure_selection(observation, selection)
    except (ValueError, LookupError, OSError, RuntimeError) as exception:
        return ToolResult(data={"status": "error", "error": str(exception)})
    return ToolResult(data=data)


def region_summary(points: np.ndarray) -> dict:
    if len(points) < 8:
        return {"status": "need_observation", "reason": "insufficient_valid_surface_samples"}
    # Report a real observed point. A midpoint can land inside an empty cavity.
    center = np.median(points, axis=0)
    surface = points[np.argmin(np.sum((points - center) ** 2, axis=1))]
    return {
        "status": "sampled",
        "surface_xyz": surface.tolist(),
        "visible_bounds_xyz": [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
        "n_valid": len(points),
    }


def measure_selection(obs: GeometryObservation, selection: ImageSelection) -> dict:
    """读取固定相机选定像素的深度样本。"""
    points, box = selection.native(obs)
    result: dict[str, Any] = {
        "definition": "selected_surface_only",
        "evidence_status": "identity_unchecked",
        "image_shape": list(obs.rgb.shape[:2]),
        "selection_image_shape": selection.image_shape,
        "world_frame_id": obs.world_frame_id,
        "step": obs.step,
        "camera": obs.camera,
        "units": "m",
    }
    if box is not None:
        r0, c0, r1, c1 = box
        indices = (slice(r0, r1), slice(c0, c1))
    else:
        rows, columns = np.asarray(points).T
        indices = (rows, columns)
    samples = obs.world_xyz[indices]
    valid = obs.valid_mask[indices]
    if selection.height_m is not None:
        if obs.up_direction is None:
            raise ValueError("A height interval requires the provider's up direction.")
        low, high = selection.height_m
        heights = samples[valid] @ obs.up_direction
        keep = (heights >= (-np.inf if low is None else low)) & (heights <= (np.inf if high is None else high))
        result.update(height_m=selection.height_m, n_height_filtered=int((~keep).sum()))
        # Preserve the positions of invalid and filtered pixels in point batches.
        within_height = np.zeros_like(valid)
        within_height[valid] = keep
        valid = within_height
    if box is not None:
        result.update(region_summary(samples[valid]), box_rc=list(box))
    else:
        result["points_rc"] = [list(point) for point in points]
        result["samples_xyz"] = [sample.tolist() if ok else None for sample, ok in zip(samples, valid)]
        if valid.any():
            result["status"] = "sampled"
        else:
            result.update(
                status="need_observation",
                reason="no_selected_points_in_height_interval" if result.get("n_height_filtered") else "no_valid_3d_at_selected_pixels",
            )
    return result
