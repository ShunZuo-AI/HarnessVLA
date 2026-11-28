# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义独立于机器人文件布局的相机观测、图像选择和多视角观测接口。"""

from __future__ import annotations
import io
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Annotated, Protocol
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


def copy_readonly_array(value: np.ndarray, dtype: type | None = None) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class GeometryObservation:
    """保存同一米制坐标系下对齐的图像与三维观测。"""

    camera: str
    step: int
    world_frame_id: str
    rgb: np.ndarray
    world_xyz: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    intrinsics: np.ndarray | None = None
    camera_to_world: np.ndarray | None = None
    up_direction: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    source_refs: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.camera.strip() or not self.world_frame_id.strip() or self.step < 0:
            raise ValueError("observation requires a camera, frame ID and recorded step")
        rgb = copy_readonly_array(self.rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB must be a uint8 array with shape [H,W,3]")
        if min(rgb.shape[:2]) < 1:
            raise ValueError("geometry images must have nonempty dimensions")
        object.__setattr__(self, "rgb", rgb)
        shape = rgb.shape[:2]
        depth = None if self.depth_m is None else copy_readonly_array(self.depth_m, float)
        if depth is not None and depth.shape != shape:
            raise ValueError("metric depth must match the RGB resolution")
        transform = self.camera_to_world
        if transform is not None:
            transform = copy_readonly_array(transform, float)
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                # Native renderers may publish a rotation computed in float32.
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1)
            ):
                raise ValueError("camera_to_world must be a finite rigid 4x4 transform")
        intrinsics = self.intrinsics
        if intrinsics is not None:
            intrinsics = copy_readonly_array(intrinsics, float)
            if (
                intrinsics.shape != (3, 3)
                or not np.isfinite(intrinsics).all()
                or abs(np.linalg.det(intrinsics)) < 1e-12
                or not np.allclose(intrinsics[2], [0, 0, 1])
            ):
                raise ValueError("intrinsics must be an invertible pinhole 3x3 matrix")
        world = self.world_xyz
        if world is None:
            if depth is None or intrinsics is None or transform is None:
                raise ValueError("supply world_xyz or depth_m with intrinsics and pose")
            rows, columns = np.indices(shape)
            pixels = np.stack((columns, rows, np.ones(shape)), axis=-1)
            camera_points = (pixels @ np.linalg.inv(intrinsics).T) * depth[..., None]
            world = camera_points @ transform[:3, :3].T + transform[:3, 3]
        world = copy_readonly_array(world, float)
        if world.shape != (*shape, 3):
            raise ValueError("world_xyz must match RGB with shape [H,W,3]")
        valid = np.isfinite(world).all(axis=-1)
        if depth is not None:
            valid &= np.isfinite(depth) & (depth > 0)
        elif transform is not None:
            optical_depth = (world - transform[:3, 3]) @ transform[:3, 2]
            valid &= np.isfinite(optical_depth) & (optical_depth > 0)
        if self.valid_mask is not None:
            supplied = np.asarray(self.valid_mask)
            if supplied.shape != shape or supplied.dtype != np.bool_:
                raise ValueError("valid_mask must be a boolean array matching RGB")
            valid &= supplied
        up = self.up_direction
        if up is not None:
            up = np.asarray(up, dtype=float)
            if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
                raise ValueError("up_direction must be a finite nonzero 3-vector")
            up = copy_readonly_array(up / np.linalg.norm(up))
        object.__setattr__(self, "world_xyz", world)
        object.__setattr__(self, "valid_mask", copy_readonly_array(valid))
        object.__setattr__(self, "depth_m", depth)
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "camera_to_world", transform)
        object.__setattr__(self, "up_direction", up)
        object.__setattr__(self, "source_refs", dict(self.source_refs))

    def optical_depth(self) -> np.ndarray | None:
        """返回已有或可由位姿推导的光轴深度。"""
        if self.depth_m is not None:
            return self.depth_m
        if self.camera_to_world is not None:
            transform = self.camera_to_world
            return (self.world_xyz - transform[:3, 3]) @ transform[:3, 2]
        return None

    def png_bytes(self) -> bytes:
        """将原始彩色图像编码给感知模型。"""
        buffer = io.BytesIO()
        Image.fromarray(self.rgb).save(buffer, format="PNG")
        return buffer.getvalue()


class ObservationProvider(Protocol):
    """解析相机和记录步骤，不暴露环境文件布局。"""

    def get_observation(self, *, camera: str, step: int) -> GeometryObservation:
        """返回对齐快照，将最新步骤解析为实际记录步骤。"""
        ...


class MultiViewObservationProvider(ObservationProvider, Protocol):
    """枚举额外已标定快照，采集由调用方负责。"""

    def additional_observations(self, primary: GeometryObservation) -> Iterable[GeometryObservation]:
        """枚举同一坐标系中的真实相机及其记录步骤。"""
        ...


Index = Annotated[int, Field(strict=True, ge=0)]
Size = Annotated[int, Field(strict=True, gt=0)]


class ImageSelection(BaseModel):
    """描述完整图像中的点或半开边界框选择。"""

    model_config = ConfigDict(extra="forbid")
    image_shape: Annotated[list[Size], Field(min_length=2, max_length=2, description="Height and width of the image used to select these pixels.")]
    points_rc: Annotated[list[Annotated[list[Index], Field(min_length=2, max_length=2)]], Field(min_length=1, max_length=16)] | None = None
    box_rc: Annotated[list[Index], Field(min_length=4, max_length=4)] | None = None
    height_m: Annotated[list[FiniteFloat | None], Field(min_length=2, max_length=2)] | None = None

    @model_validator(mode="after")
    def check_extent(self):
        if (self.points_rc is None) == (self.box_rc is None):
            raise ValueError("Supply points_rc or box_rc.")
        h, w = self.image_shape
        for index, (r, c) in enumerate(self.points_rc or ()):
            if not (r >= h or c >= w):
                continue
            raise ValueError(
                f"Pixel [{r}, {c}] at index {index} exceeds image_shape [{h}, {w}]. "
                f"Choose rows 0..{h - 1} and columns 0..{w - 1} on the same "
                "image used to declare image_shape."
            )
        if self.box_rc:
            r0, c0, r1, c1 = self.box_rc
            if not (r0 < r1 <= h and c0 < c1 <= w):
                raise ValueError(
                    f"box_rc={self.box_rc} is invalid for image_shape [{h}, {w}]. "
                    f"Use 0 <= top < bottom <= {h} and 0 <= left < right <= {w}. "
                    "Select the visible box on the same image used to declare image_shape."
                )
        if self.height_m is not None:
            low, high = self.height_m
            if low is not None and high is not None and low > high:
                raise ValueError("height_m is [low, high] in metres and requires low <= high.")
        return self

    def native(self, obs: GeometryObservation):
        """将像素中心和半开边界框映射到实测图像。"""
        h, w = self.image_shape
        nh, nw = obs.rgb.shape[:2]
        if h * nw != w * nh:
            raise ValueError("Selection must use the full calibrated image at its original aspect ratio.")
        if self.points_rc is not None:
            return [(min(nh - 1, (2 * r + 1) * nh // (2 * h)), min(nw - 1, (2 * c + 1) * nw // (2 * w))) for r, c in self.points_rc], None
        r0, c0, r1, c1 = self.box_rc
        return [], (r0 * nh // h, c0 * nw // w, (r1 * nh + h - 1) // h, (c1 * nw + w - 1) // w)
