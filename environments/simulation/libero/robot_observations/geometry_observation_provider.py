# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，将已保存的相机数据适配到共享 RGB-D 几何观测接口。"""

from __future__ import annotations
from collections.abc import Iterable
from uuid import uuid4
import numpy as np
from harnessvla.session import EnvState
from toolkits.camera_observation_types import GeometryObservation


class LiberoGeometryObservations:
    """读取指定步骤已记录的图像、米制坐标和标定。"""

    def __init__(self, state: EnvState):
        self.state = state
        self.world_frame = f"libero_world/{uuid4().hex}"

    def get_observation(self, *, camera: str, step: int) -> GeometryObservation:
        if camera not in {"agentview", "wrist"}:
            raise ValueError("LIBERO geometry cameras are agentview and wrist")
        record = self.state.get(step)
        nn = record.step_idx
        for suffix in ("_high", ""):
            rgb_name = f"{camera}{suffix}.png"
            world_name = f"{camera}_world{suffix}.npz"
            meta_name = f"{camera}_metadata{suffix}.json"
            if meta_name not in record.artifacts:
                meta_name = f"{camera}_metadata.json"
            names = [rgb_name, world_name, meta_name]
            if not set(names).issubset(record.artifacts):
                continue
            rgb = self.state.load(rgb_name, step=nn)
            metadata = self.state.load(meta_name, step=nn)
            h, w = rgb.shape[:2]
            if w * metadata["height"] != h * metadata["width"]:
                raise ValueError("recorded calibration and RGB aspect ratios differ")
            scale = np.diag([w / metadata["width"], h / metadata["height"], 1.0])
            return GeometryObservation(
                camera=camera,
                step=nn,
                world_frame_id=self.world_frame,
                rgb=rgb,
                world_xyz=self.state.load(world_name, step=nn),
                intrinsics=scale @ metadata["intrinsic_K"],
                camera_to_world=metadata["extrinsic_cam2world"],
                up_direction=np.array([0.0, 0.0, 1.0]),
                source_refs={name: str(self.state.artifact_path(name, step=nn)) for name in names},
            )
        raise ValueError(f"no matching calibrated RGB-D pair for {camera} at step {nn}")

    def additional_observations(self, primary: GeometryObservation) -> Iterable[GeometryObservation]:
        """从同一步骤读取另一台已标定相机的观测。"""
        other = "wrist" if primary.camera == "agentview" else "agentview"
        if not any(name in self.state.get(primary.step).artifacts for name in (f"{other}_high.png", f"{other}.png")):
            return
        yield self.get_observation(camera=other, step=primary.step)
