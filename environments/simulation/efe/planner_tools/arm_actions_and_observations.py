# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""efe 接入，定义此机器人的工具参数、处理函数和观测产物保存方式。"""

from __future__ import annotations
import io
from collections.abc import Mapping
from typing import Annotated, Any, Literal
import imageio.v2 as imageio
import numpy as np
from pydantic import Field
from environments.simulation.efe.robot_connection_and_control.robot_command_client import EfeEnvClient
from harnessvla.session import EnvState, StepRecord
from harnessvla.tools import ToolResult, tool

# 低分辨率图像缩小四倍，像素坐标需乘四后才能使用原始相机标定。
resolution_factors = {"full": 1, "low": 4}


def camera_slug(camera: str) -> str:
    """将相机名转换为安全文件名。"""
    return "".join(character if character.isalnum() or character in "_.-" else "_" for character in camera)


def camera_artifact(camera: str, episode: int, step: int | None) -> str:
    """返回相机图像产物名称。"""
    slug = camera_slug(camera)
    tag = f"ep{int(episode):03d}"
    if step is None:
        return f"camera_{slug}_{tag}.png"
    return f"camera_{slug}_{tag}_s{int(step):06d}.png"


def depth_artifact(camera: str, episode: int, step: int | None) -> str:
    """返回以米为单位的深度图产物名称。"""
    slug = camera_slug(camera)
    tag = f"ep{int(episode):03d}"
    if step is None:
        return f"depth_{slug}_{tag}.npy"
    return f"depth_{slug}_{tag}_s{int(step):06d}.npy"


def proprio_map(spec: dict[str, Any], payload: dict[str, Any]) -> dict[str, float]:
    """将响应中的本体状态转换为名称到数值的映射。"""
    layout = payload.get("layout") or spec.get("proprio_layout") or []
    values = payload.get("now") or []
    return {name: float(value) for name, value in zip(layout, values, strict=False)}


def summarize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """返回代理选择命令所需的能力信息。"""
    kinematics = spec.get("kinematics") or {}
    return {
        "protocol": spec.get("protocol"),
        "robot": spec.get("robot"),
        "control_hz": spec.get("control_hz"),
        "max_chunk_s": spec.get("max_chunk_s"),
        "max_control_steps": spec.get("max_control_steps"),
        "max_frames_per_call": spec.get("max_frames_per_call"),
        "action_types": {
            name: {
                "dim": action.get("dim"),
                "layout": action.get("layout"),
                "limits": action.get("limits"),
                "units": action.get("units"),
                "semantics": action.get("semantics"),
            }
            for name, action in (spec.get("action_types") or {}).items()
            if isinstance(action, dict)
        },
        "cameras": sorted((spec.get("cameras") or {}).keys()),
        "default_cameras": spec.get("default_cameras"),
        "proprio_groups": spec.get("proprio_groups"),
        "tcp_frames": kinematics.get("tcp_frames"),
        "ik_targets": kinematics.get("ik_targets"),
        "joint_names": kinematics.get("joint_names"),
        "budget": spec.get("budget"),
        "success_signal": spec.get("success_signal"),
        "world": spec.get("world"),
    }


def encode_frame_as_png(frame: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    imageio.imwrite(buffer, np.asarray(frame, dtype=np.uint8), format="png")
    return buffer.getvalue()


class EfeTools:
    """向代理提供单个 EFE 回合的访问接口。"""

    def __init__(self, *, client: EfeEnvClient, state: EnvState) -> None:
        self.client = client
        self._state = state
        # 用回合索引绑定图像，避免重置后相同步数引用旧帧。
        self._frames: dict[str, str] = {}
        self._camera_geometry: dict[str, Any] = {}
        self._camera_geometry_episode = client.reset_calls

    def latest_frames(self) -> dict[str, str]:
        """返回最近一次观测保存的产物名称。"""
        return dict(self._frames)

    def latest_camera_geometry(self) -> dict[str, Any]:
        """返回当前回合最新观测的相机标定。"""
        if self._camera_geometry_episode != self.client.reset_calls:
            return {}
        return dict(self._camera_geometry)

    @tool(readonly=True)
    def efe_spec(self) -> ToolResult:
        """Return the robot's action types, limits, cameras, proprioception, and kinematics.

        Call this once before acting. Action layouts differ between EFE tasks.
        """
        return ToolResult(data=summarize_spec(self.client.spec))

    @tool(readonly=True)
    def efe_observe(self, cameras: list[str] | None = None, depth: bool = False, resolution: Literal["full", "low"] = "full") -> ToolResult:
        """Return camera frames, calibration, and proprioception without moving the robot.

        Args:
            cameras: Camera names from efe_spec. Default: the task's default cameras.
            depth: Also return the last frame's depth map, in metres, as a .npy artifact.
            resolution: ``full`` returns the service frame; ``low`` shrinks each
                side by four. Multiply pixel coordinates from a low frame by 4
                before using them with camera metadata.
        """
        result = self.client.observe(cameras=cameras, depth=depth)
        metadata = result.meta
        factor = resolution_factors[resolution]
        # Keep the response order so each label stays with its image.
        cameras_shown = list(result.last)
        frames = {name: np.asarray(frame) for name, frame in result.last.items()}
        images = [encode_frame_as_png(frame[::factor, ::factor]) for frame in frames.values()]
        sim_step = metadata.get("step")
        data: dict[str, Any] = {
            "step": sim_step,
            "control_steps": metadata.get("control_steps"),
            "sim_time_s": metadata.get("sim_time_s"),
            "time_left_s": metadata.get("time_left_s"),
            "done": metadata.get("done"),
            "reason": metadata.get("reason"),
            "cameras": cameras_shown,
            "image_downsample": factor,
            "proprio": proprio_map(self.client.spec, metadata.get("proprio") or {}),
        }
        camera_geometry: dict[str, Any] = {}
        calibration = metadata.get("cameras")
        if isinstance(calibration, dict) and calibration:
            camera_geometry["camera_calibration"] = calibration
        extrinsics = result.extrinsic_cv or {}
        frame_extrinsics = {name: np.asarray(value, dtype=np.float64).tolist() for name, value in extrinsics.items()}
        if frame_extrinsics:
            camera_geometry["frame_extrinsics_cv"] = frame_extrinsics
        data.update(camera_geometry)
        # 保存完整分辨率图像；resolution 仅影响发送给模型的图像。
        episode = self.client.reset_calls
        self._camera_geometry = camera_geometry
        self._camera_geometry_episode = episode
        frame_paths: dict[str, str] = {}
        self._frames = {}
        for name, frame in frames.items():
            artifact = camera_artifact(name, episode, sim_step)
            saved = self._state.save(artifact, frame, step=None)
            if saved is not None:
                self._frames[name] = saved
                frame_paths[name] = str(self._state.artifact_path(saved, step=None))
        data["episode"] = episode
        if frame_paths:
            data["camera_paths"] = frame_paths
        if depth and result.last_depth:
            data["depth_units"] = "metres"
            data["depth_invalid"] = 0
            for name, frame in result.last_depth.items():
                artifact = depth_artifact(name, episode, sim_step)
                saved = self._state.save(artifact, np.asarray(frame), step=None)
                if saved is not None:
                    data.setdefault("depth_paths", {})[name] = str(self._state.artifact_path(saved, step=None))
        return ToolResult(data=data, images=images)

    @tool(readonly=True)
    def efe_status(self) -> ToolResult:
        """Return the episode's call, control-step, and time counters, and whether it has ended."""
        status = self.client.status()
        data = {key: status.get(key) for key in ("step", "calls", "control_steps", "done", "reason", "elapsed_s")}
        # Tasks with resets or a step limit add these fields; keep them when present.
        for key in ("episode", "resets_left", "step_limit", "steps_left"):
            if key in status:
                data[key] = status[key]
        return ToolResult(data=data)

    @tool(readonly=True)
    def efe_recover(self, timeout_s: int = 600) -> ToolResult:
        """Recover the same episode after a connection error.
        The failed call may have executed; read status before sending another action.

        Args:
            timeout_s: Maximum wait in seconds.
        """
        status = self.client.wait_ready(float(timeout_s))
        return ToolResult(data={key: status.get(key) for key in ("done", "reason", "step", "calls", "control_steps")})

    @tool
    def efe_submit(
        self,
        action_type: str,
        actions: Annotated[list[list[float]], Field(description="Rows in the action layout order; [] for done.")],
        dt: Annotated[float | None, Field(description="Seconds between rows. Default: one control period.")] = None,
    ) -> ToolResult:
        """Send one action chunk to the robot. The service executes it, then returns.

        Prefer the high-level skills when they are available. Invalid actions are
        rejected before the simulator runs, so a rejected call does not count.
        """
        result = self.client.submit(action_type, actions, dt=dt)
        metadata = result.meta
        return ToolResult(
            data={
                "action_type": action_type,
                "executed_rows": metadata.get("executed_rows", len(actions)),
                "control_steps_chunk": metadata.get("control_steps_chunk"),
                "done": metadata.get("done"),
                "reason": metadata.get("reason"),
                "clipped": metadata.get("clipped"),
                "time_left_s": metadata.get("time_left_s"),
            }
        )

    @tool
    def efe_reset(self, cameras: list[str] | None = None) -> ToolResult:
        """Discard this attempt and reset to its frozen start; only the final episode is graded.
        Requires a remaining reset budget and is unavailable after success.

        Args:
            cameras: Camera names for the new episode's first frame.
        """
        metadata = self.client.reset(cameras=cameras)
        # The new episode restarts at step 0. Earlier frames stay bound to the
        # records that captured them and must not attach to the new episode.
        self._frames = {}
        self._camera_geometry = {}
        self._camera_geometry_episode = self.client.reset_calls
        return ToolResult(data={key: metadata.get(key) for key in ("episode", "resets_left", "step", "control_steps", "done", "reason")})

    @tool
    def efe_end_episode(self) -> ToolResult:
        """End the episode now; the verifier grades the state it ended in.

        Available only when efe_spec reports ``success_signal="hidden"``: the
        service never reports success, so the agent decides when it is done.
        Ending before the goal is a failure.
        """
        status = self.client.finish()
        return ToolResult(data={key: status.get(key) for key in ("ok", "episode", "resets_left", "step", "control_steps", "done", "reason")})


def dump_state(
    client: EfeEnvClient,
    state: EnvState,
    *,
    command: dict[str, Any],
    result: dict[str, Any],
    elapsed_s: float,
    frames: Mapping[str, str] | None = None,
    camera_geometry: dict[str, Any] | None = None,
) -> StepRecord:
    """记录当前本体状态，不请求相机图像。"""
    metadata = client.last_meta
    if not metadata.get("proprio") and not client.done:
        metadata = client.observe(video="none").meta
    state_data = {
        "proprio": proprio_map(client.spec, metadata.get("proprio") or {}),
        "episode": client.reset_calls,
        "step": metadata.get("step"),
        "control_steps": metadata.get("control_steps"),
        "sim_time_s": metadata.get("sim_time_s"),
        "time_left_s": metadata.get("time_left_s"),
        "done": metadata.get("done"),
        "reason": metadata.get("reason"),
        # The camera list and the bound frames tell view_env_state which
        # images belong to this record.
        "cameras": sorted((client.spec.get("cameras") or {}).keys()),
        "frames": dict(frames or {}),
    }
    state_data.update(camera_geometry or {})
    with state.record_step(state=state_data, command=command, result=result, elapsed_s=elapsed_s, terminated=bool(metadata.get("done"))) as step:
        pass
    return state.get(step)


@tool(readonly=True, exclude=("state",))
def view_env_state(step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1, *, state: EnvState) -> ToolResult:
    """Read a recorded state snapshot, including the command that produced it.

    Images are the frames saved by the last observation before the record was
    written, bound by artifact name when the record was captured. A record
    written before any observation has no images.
    """
    try:
        record = state.get(step)
    except (LookupError, ValueError) as exception:
        return ToolResult(data={"error": f"state step not available: {exception}"})
    data = record.to_blob()
    images: list[bytes] = []
    frame_paths: dict[str, str] = {}
    for camera, name in (record.state.get("frames") or {}).items():
        if not state.exists(name, step=None):
            continue
        images.append(state.load_bytes(name, step=None))
        frame_paths[camera] = str(state.artifact_path(name, step=None))
    if frame_paths:
        data["camera_images"] = frame_paths
    return ToolResult(data=data, images=images)
