# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""对已记录的相机图像做分割，保留与该帧对齐的掩码证据。"""

from __future__ import annotations
import threading
from typing import TYPE_CHECKING, Annotated, Protocol
from uuid import uuid4
import numpy as np
from pydantic import Field, ValidationError
from harnessvla.session import EnvState
from harnessvla.tools import ToolResult, tool
from toolkits.camera_observation_types import GeometryObservation, ImageSelection, Index, ObservationProvider, Size

if TYPE_CHECKING:
    from harnessvla.visual_perception.sam3_client import Sam3Result


class Segmenter(Protocol):
    """使用文本或正向行列点提示生成掩码。"""

    def segment(self, image: bytes, *, text_prompt: str | None = None, point: list[int] | None = None, min_score: float = 0.2) -> Sam3Result:
        """返回与输入图像分辨率一致的掩码或无候选结果。"""
        ...


class SegmentTool:
    """对固定 RGB-D 快照分割，复用调用方模型与标定。"""

    def __init__(self, *, observations: ObservationProvider, state: EnvState, segmenter: Segmenter | None) -> None:
        self._observations = observations
        self._state = state
        self._namespace = uuid4().hex[:12]
        self._segmenter = segmenter
        self._lock = threading.Lock()
        self._index = 0

    @tool(readonly=True)
    def segment(
        self,
        camera: Annotated[str, Field(min_length=1, max_length=128)],
        prompt: Annotated[str, Field(max_length=1024)] = "",
        step: Annotated[int, Field(ge=-1)] = -1,
        point: Annotated[list[Index], Field(min_length=2, max_length=2)] | None = None,
        image_shape: Annotated[list[Size], Field(min_length=2, max_length=2)] | None = None,
        min_score: Annotated[float, Field(ge=0, le=1)] = 0.2,
    ) -> ToolResult:
        """Get a candidate mask, overlay, detection score and optional world median from a recorded camera frame.

        Supply text, one positive point [row,col], or both. With both, the
        top text mask must cover the point. Give the shape of the image where
        the point was selected. Text alone can omit image_shape. Confirm the
        intended object before using a candidate's coordinates.
        """
        try:
            prompt = prompt.strip()
            if not prompt and point is None:
                raise ValueError("Supply a text prompt, a positive point [row,col], or both.")
            if point is not None and image_shape is None:
                raise ValueError("Give the image_shape of the image where the point was selected.")
            observation = self._observations.get_observation(camera=camera, step=step)
            if observation.camera != camera or (step >= 0 and observation.step != step):
                raise ValueError("Provider returned a different camera or step.")
            return self.segment_observation(
                observation,
                observation.png_bytes(),
                tag=self._namespace,
                prompt=prompt or None,
                point=point,
                image_shape=image_shape,
                min_score=min_score,
                summarize=True,
                prefix="segment",
            )
        except (ValueError, LookupError, OSError, RuntimeError) as exception:
            return ToolResult(
                data={
                    "status": "error",
                    "error": exception.errors(include_input=False)[0]["msg"] if isinstance(exception, ValidationError) else str(exception),
                    "camera": camera,
                    "step": step,
                }
            )

    def segment_observation(
        self,
        observation: GeometryObservation,
        image: bytes,
        *,
        tag: str,
        prompt: str | None = None,
        point: list[int] | None = None,
        image_shape: list[int] | None = None,
        min_score: float = 0.2,
        summarize: bool = False,
        prefix: str = "geometry_segment",
    ) -> ToolResult:
        """分割固定快照并保存掩码及来源标识。"""
        prompt = (prompt or "").strip() or None
        if prompt is None and point is None:
            raise ValueError("Supply a text prompt, a positive point [row,col], or both.")
        if self._segmenter is None:
            raise ValueError("region geometry requires an injected segmenter")
        if point is not None:
            selection = ImageSelection(image_shape=list(observation.rgb.shape[:2]) if image_shape is None else image_shape, points_rc=[point])
            pixels, _ = selection.native(observation)
            point = list(pixels[0])
        check_text_mask = prompt is not None and point is not None
        result = self._segmenter.segment(image, text_prompt=prompt, point=None if prompt else point, min_score=min_score)
        mask = np.asarray(result.mask) if result.found else None
        reason = None
        if mask is not None:
            if mask.dtype != np.bool_ or mask.shape != observation.rgb.shape[:2]:
                raise ValueError("segmentation mask must be boolean and match RGB")
            if check_text_mask and not mask[tuple(point)]:
                mask = None
                reason = "text_mask_misses_positive_point"
        with self._lock:
            index = self._index
            self._index += 1
        step = observation.step
        state = self._state
        data = {
            "found": mask is not None,
            "camera": observation.camera,
            "source_step": step,
            "world_frame_id": observation.world_frame_id,
            "mode": "text" if prompt else "point",
            "prompt": prompt,
            "point": point,
            "min_score": min_score,
            "score": None if result.score is None else float(result.score),
            "mask_artifact": None,
        }
        if check_text_mask:
            data["mode"] = "text_with_point_check"
        if summarize:
            data.update(step=step, image_shape=list(observation.rgb.shape[:2]), evidence_status="identity_unchecked", units="m", world_xyz=None)
        images = []
        if mask is not None:
            if summarize:
                if not mask.any():
                    raise ValueError("Segmenter returned an empty foreground mask.")
                if point is not None and not mask[tuple(point)]:
                    raise ValueError("Returned mask does not include the positive point.")
                valid = mask & observation.valid_mask
                n_valid = int(valid.sum())
                data.update(box=getattr(result, "box", None), n_valid=n_valid, definition="visible_mask_coordinate_median")
                if n_valid >= 10:
                    data["world_xyz"] = np.median(observation.world_xyz[valid], axis=0).tolist()
                else:
                    data["world_error"] = "too few valid metric samples in mask"
            mask_name = f"{prefix}_mask_{tag}_{index:03d}.npz"
            data["mask_artifact"] = state.save(mask_name, mask, step=step)
            if data["mask_artifact"] is None:
                raise RuntimeError("failed to persist segmentation mask")
            mask_overlay = observation.rgb.copy()
            red = np.zeros_like(mask_overlay)
            red[..., 0] = 255
            mask_overlay[mask] = (0.55 * mask_overlay[mask] + 0.45 * red[mask]).astype(np.uint8)
            overlay_name = f"{prefix}_overlay_{tag}_{index:03d}.png"
            data["overlay_artifact"] = state.save(overlay_name, mask_overlay, step=step)
            if data["overlay_artifact"] is None:
                raise RuntimeError("failed to persist segmentation overlay")
            images.append(state.load_bytes(overlay_name, step=step))
        else:
            data["reason"] = reason or result.reason or "segmenter found no mask"
            if check_text_mask:
                data["status"] = "need_observation"
        name = f"{prefix}_{tag}_{index:03d}.json"
        if state.save(name, data, step=step) is None:
            raise RuntimeError("failed to persist segmentation evidence")
        data["segment_artifact"] = name
        return ToolResult(data=data, images=images)
