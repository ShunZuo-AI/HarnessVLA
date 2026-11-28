# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robocasa 接入，定义此机器人的工具参数、处理函数和观测产物保存方式。"""

from __future__ import annotations
from pathlib import Path
from typing import Annotated, Literal
import numpy as np
from pydantic import Field
from environments.simulation.robocasa.planner_tools.robot_action_primitives import RoboCasaPrimitives
from harnessvla.session import EnvState, StepRecord
from harnessvla.tools import ToolResult
from harnessvla.tools.declare_planner_tools import tool

# 超出保留窗口后删除旧深度和世界坐标文件，限制磁盘占用。
heavy_artifacts = ("agentview_depth.npz", "agentview_world.npz", "wrist_depth.npz", "wrist_world.npz", "agentview_world_high.npz", "navview_world.npz")

# Artifact base names exposed to the agent for each camera (high-res first).
camera_image_artifacts = {"agentview": ("agentview_high.png", "agentview.png"), "navview": ("navview.png",), "wrist": ("wrist_high.png", "wrist.png")}

# Camera -> (low-res world map artifact, high-res world map artifact or None)
camera_world_artifacts = {
    "agentview": ("agentview_world.npz", "agentview_world_high.npz"),
    "navview": ("navview_world.npz", None),
    "wrist": ("wrist_world.npz", None),
}


def dump_state(primitives: RoboCasaPrimitives, env_state: EnvState, log: dict | None = None) -> StepRecord:
    """通过状态存储记录一次 RoboCasa 观测。"""
    state_dict = primitives.current_state_dict()
    log = log or {}
    with env_state.record_step(
        state=state_dict["state"],
        terminated=state_dict["robocasa_terminated"],
        truncated=False,
        command=log.get("command"),
        result=log.get("result"),
        elapsed_s=log.get("elapsed_s"),
        extras={
            "task_language": state_dict["task_language"],
            "success": state_dict["success"],
            "task_progress": state_dict["task_progress"],
            "vla_desync": primitives._vla_desync,
        },
    ) as step_idx:
        save_observation_artifacts(primitives, env_state, step_idx)
        env_state.prune_artifacts(heavy_artifacts, step=step_idx, keep_last=primitives._keep_heavy)
    return env_state.get(step_idx)


def save_observation_artifacts(primitives: RoboCasaPrimitives, env_state: EnvState, step_idx: int) -> None:
    """渲染并保存指定步骤的观测产物。"""
    environment = primitives.env
    hi_res = primitives.hi_res

    for camera, image_name, depth_name, world_name, meta_name in (
        ("agentview", "agentview.png", "agentview_depth.npz", "agentview_world.npz", "agentview_metadata.json"),
        ("wrist", "wrist.png", "wrist_depth.npz", "wrist_world.npz", "wrist_metadata.json"),
    ):
        rgb, depth = environment.render_camera(camera, depth=True)
        env_state.save(image_name, rgb, step=step_idx)
        env_state.save(depth_name, depth.astype(np.float32), step=step_idx)
        env_state.save(world_name, environment.world_map(camera).astype(np.float32), step=step_idx)
        if camera not in primitives._cam_meta_cache or camera == "wrist":
            primitives._cam_meta_cache[camera] = environment.get_camera_meta(camera)
        env_state.save(meta_name, primitives._cam_meta_cache[camera], step=step_idx)

    if hi_res:
        hrgb, _ = environment.render_camera("agentview", hi_res, hi_res, depth=True)
        env_state.save("agentview_high.png", hrgb, step=step_idx)
        env_state.save("agentview_world_high.npz", environment.world_map("agentview", hi_res, hi_res).astype(np.float16), step=step_idx)

    nrgb, _ = environment.render_camera("navview", depth=True)
    nworld = environment.world_map("navview").astype(np.float32)
    env_state.save("navview.png", nrgb, step=step_idx)
    env_state.save("navview_world.npz", nworld, step=step_idx)
    floor = (nworld[:, :, 2] < 0.12) & (nworld[:, :, 2] > -0.2)
    overlay = nrgb.copy()
    overlay[floor] = [0, 255, 0]
    env_state.save("navview_floor.png", overlay, step=step_idx)


@tool(readonly=True, exclude=("state",))
def view_env_state(step: int | None = None, *, state: EnvState) -> ToolResult:
    """Read step NN from states.json + the matching state images in the output dir. If step is null, returns the latest entry. Each entry contains the env state, robocasa_terminated flag, task_progress, vla_desync status, and log. Embeds available PNGs as multimodal image content blocks. Use calibration-frame agentview images for pixel back-projection; use navview for base navigation and floor walkability; use wrist for close-range details near the gripper.

    Args:
        step: Step number; 0 = initial. Null = latest.
    """
    images: list[bytes] = []
    try:
        record = state.get(step if step is not None else -1)
    except Exception as exception:
        return ToolResult(data={"error": f"state step not available: {exception}"})

    nn = record.step_idx
    extras = record.extras
    out: dict = {
        "step": nn,
        "task_progress": extras.get("task_progress", {}),
        "task_language": extras.get("task_language", ""),
        "state": record.state,
        "robocasa_terminated": record.terminated,
        "vla_desync": extras.get("vla_desync", False),
        "success": extras.get("success", False),
        "log": {"command": record.command, "result": record.result, "elapsed_s": record.elapsed_s},
        "images": [],
    }

    for kind, candidates in (
        ("camera", camera_image_artifacts["agentview"]),
        ("navigation", camera_image_artifacts["navview"]),
        ("wrist", camera_image_artifacts["wrist"]),
    ):
        for name in candidates:
            if name not in record.artifacts:
                continue
            try:
                images.append(state.load_bytes(name, step=nn))
            except FileNotFoundError:
                continue
            label = {"camera": ("calibration_frame", "agentview"), "navigation": ("nav_view", "navview"), "wrist": ("calibration_frame", "wrist")}[kind]
            out["images"].append({"role": label[0], "camera": label[1], "artifact": name})
            break

    return ToolResult(data=out, images=images)


@tool(readonly=True, exclude=("state",))
def back_project_batch(
    pixels: Annotated[list[Annotated[list[int], Field(min_length=2, max_length=2)]], Field(min_length=1, max_length=50)],
    step: int | None = None,
    camera: Literal["agentview", "navview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "low",
    *,
    state: EnvState,
) -> ToolResult:
    """Read world XYZ for up to 50 pixels; return per-pixel coordinates and summary.median_xyz.
    Sample several target pixels for robust localization.

    Args:
        pixels: List of [row, col] pixel coordinates (max 50)
        step: Depth / world-map step to use (default latest).
        camera: Camera to back-project from (default agentview).
        resolution: Coordinate system for pixels (default low). Use 'low' for the standard 256x256 world map.
    """
    low_name, hi_name = camera_world_artifacts[camera]
    source_artifact = hi_name if resolution == "high" else low_name
    if source_artifact is None:
        return ToolResult(data={"error": f"{camera} has no {resolution}-resolution world map"})

    try:
        record = state.get(step if step is not None else -1)
    except Exception as exception:
        return ToolResult(data={"error": f"state step not available: {exception}"})
    nn = record.step_idx
    if source_artifact not in record.artifacts:
        return ToolResult(data={"error": (f"{camera} {resolution}-resolution world map not recorded for step {nn}")})

    try:
        world_map = state.load(source_artifact, step=nn)
    except Exception as exception:
        return ToolResult(data={"error": f"{source_artifact} not found for step {nn}: {exception}"})

    results = []
    valid_xyzs = []
    for pixel in pixels:
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False, "error": "pixel must be [row, col]"})
            continue
        row, col = int(pixel[0]), int(pixel[1])
        h, w = world_map.shape[:2]
        if row < 0 or row >= h or col < 0 or col >= w:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False, "error": f"pixel ({row},{col}) out of bounds ({h}x{w})"})
            continue
        xyz = world_map[row, col, :3]
        if not np.isfinite(xyz).all() or abs(float(xyz.sum())) <= 1e-6:
            results.append({"pixel": pixel, "world_xyz": None, "valid": False, "error": "invalid world xyz at pixel"})
            continue
        results.append({
            "pixel": [row, col],
            "world_xyz": [round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)],
            "valid": True,
            "error": None,
        })
        valid_xyzs.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])

    summary: dict = {"valid_count": len(valid_xyzs), "total_count": len(pixels)}
    if valid_xyzs:
        median = np.median(valid_xyzs, axis=0)
        summary["median_xyz"] = [round(float(median[0]), 4), round(float(median[1]), 4), round(float(median[2]), 4)]

    return ToolResult(data={"results": results, "summary": summary, "step": nn, "camera": camera, "resolution": resolution})


@tool(readonly=True, exclude=("state",))
def query_world_map(
    z_min: float = 0.85,
    z_max: float = 0.95,
    x_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    y_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    camera: Literal["agentview", "navview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "low",
    min_cluster_size: int = 10,
    *,
    state: EnvState,
) -> ToolResult:
    """Find connected surface clusters within inclusive world-Z bounds and optional X/Y bounds.

    Args:
        z_min: Minimum Z in meters (default 0.85 for counter height).
        z_max: Maximum Z in meters (default 0.95 for counter height).
        x_range: Optional X range [min, max] in meters; null = no filter.
        y_range: Optional Y range [min, max] in meters; null = no filter.
        camera: Camera world map to query (default agentview).
        resolution: World map resolution (default low).
        min_cluster_size: Minimum pixels per cluster to report (default 10).
    """
    low_name, hi_name = camera_world_artifacts[camera]
    source_artifact = hi_name if resolution == "high" else low_name
    if source_artifact is None:
        return ToolResult(data={"error": f"{camera} has no {resolution}-resolution world map"})

    try:
        record = state.get(-1)
    except Exception:
        return ToolResult(data={"error": "no state trace available"})
    nn = record.step_idx
    if source_artifact not in record.artifacts:
        return ToolResult(data={"error": (f"{camera} {resolution}-resolution world map not found for step {nn}")})
    try:
        world_map = state.load(source_artifact, step=nn)
    except Exception:
        return ToolResult(data={"error": (f"{camera} {resolution}-resolution world map not found for step {nn}")})

    z = world_map[:, :, 2]
    mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
    if x_range:
        x = world_map[:, :, 0]
        mask &= (x >= x_range[0]) & (x <= x_range[1])
    if y_range:
        y = world_map[:, :, 1]
        mask &= (y >= y_range[0]) & (y <= y_range[1])

    ys, xs = np.where(mask)
    total_pixels = len(ys)
    if total_pixels < min_cluster_size:
        return ToolResult(data={"clusters": [], "summary": {"total_clusters": 0, "total_pixels_matched": 0}})

    h, w = world_map.shape[:2]
    grid_cells = max(8, min(32, h // 32))
    cell_h = max(1, h // grid_cells)
    cell_w = max(1, w // grid_cells)
    cells: dict[tuple[int, int], dict] = {}
    for i in range(0, len(ys), 5):
        y, x = int(ys[i]), int(xs[i])
        gy, gx = y // cell_h, x // cell_w
        key = (gy, gx)
        if key not in cells:
            cells[key] = {"pixels": [], "world_pts": []}
        cells[key]["pixels"].append((y, x))
        cells[key]["world_pts"].append(world_map[y, x, :3])

    clusters = []
    for data in cells.values():
        if len(data["pixels"]) < min_cluster_size:
            continue
        pts = np.array(data["world_pts"])
        center = np.median(pts, axis=0)
        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        center_idx = len(data["pixels"]) // 2
        clusters.append({
            "center_xyz": [round(float(center[0]), 4), round(float(center[1]), 4), round(float(center[2]), 4)],
            "pixel_count": len(data["pixels"]),
            "bbox_xyz": {
                "min": [round(float(bbox_min[0]), 4), round(float(bbox_min[1]), 4), round(float(bbox_min[2]), 4)],
                "max": [round(float(bbox_max[0]), 4), round(float(bbox_max[1]), 4), round(float(bbox_max[2]), 4)],
            },
            "sample_pixels": [list(data["pixels"][center_idx])],
        })

    clusters.sort(key=lambda c: -c["pixel_count"])
    return ToolResult(data={"clusters": clusters[:20], "summary": {"total_clusters": len(clusters[:20]), "total_pixels_matched": total_pixels}})


@tool(readonly=True)
def finish(status: Literal["success", "failure", "stuck"], summary: str) -> ToolResult:
    """Declare the task finished. Call when robocasa_terminated becomes True (success detected), or when genuinely stuck after honest exploration. Provide a 1-3 sentence summary of what worked and what failed.

    Args:
        status: Task outcome classification.
        summary: 1-3 sentence summary of what worked / what failed.
    """
    return ToolResult(data={"_finish": True, "status": status, "summary": summary})


primitive_actions = frozenset({
    "move_to",
    "move_delta",
    "rotate_pitch",
    "set_gripper",
    "release",
    "scripted_grasp",
    "execute_action",
    "rldx_skill",
    "rldx_arm",
    "navigate_to",
    "move_base",
    "reset",
})


def write_recipe_from_states(state: EnvState, recipe_tag: str, *, output_dir: Path | str | None = None) -> str:
    """导出动作命令，探索时仅保留成功尝试。"""
    records = state.records()
    if output_dir is not None:
        if not records or not records[-1].extras.get("success", False):
            return ""
        last_reset = max(
            (
                record.step_idx
                for record in records
                if (record.command or {}).get("action") == "reset" and not (isinstance(record.result, dict) and record.result.get("error"))
            ),
            default=-1,
        )
        records = [record for record in records if record.step_idx > last_reset]
    commands = []
    for record in records:
        command = record.command
        if not isinstance(command, dict):
            continue
        if command.get("action") not in primitive_actions:
            continue
        result = record.result
        if isinstance(result, dict) and result.get("error"):
            continue
        commands.append(command)
    recipe_name = f"{recipe_tag}_recipe.jsonl"
    destination = EnvState(Path(output_dir)) if output_dir is not None else state
    destination.save(recipe_name, commands, step=None)
    return recipe_name
