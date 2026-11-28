# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""从 SAM3 掩码计算视觉锚点和几何信息，供记录与回放使用。"""

import numpy as np

anchor_method = "sam3_mask_centroid_floor_v1"


def mask_geometry(mask) -> dict:
    """记录用于验证整数质心像素的掩码统计。"""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("Anchor requires a nonempty two-dimensional mask")
    rows, columns = np.nonzero(mask)
    count = int(rows.size)
    moments = [count, int(rows.sum()), int(columns.sum())]
    return {"anchor_method": anchor_method, "mask_shape": list(mask.shape), "mask_moments": moments, "centroid_rc": [moments[1] // count, moments[2] // count]}


def centroid_pixel(result: dict) -> tuple[int, int]:
    """校验记录与当前掩码统计，拒绝质心变化。"""
    if result.get("anchor_method") != anchor_method:
        raise ValueError("Unsupported anchor derivation; record mask centroids again")
    shape, moments = result.get("mask_shape"), result.get("mask_moments")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or not all(type(moment) is int and moment > 0 for moment in shape)
        or not isinstance(moments, list)
        or len(moments) != 3
        or not all(type(moment) is int and moment >= 0 for moment in moments)
    ):
        raise ValueError("Invalid mask moments")
    count, row_sum, col_sum = moments
    if not 1 <= count <= shape[0] * shape[1]:
        raise ValueError("Invalid mask area")
    if row_sum > count * (shape[0] - 1) or col_sum > count * (shape[1] - 1):
        raise ValueError("Mask moments outside image")
    pixel = [row_sum // count, col_sum // count]
    if result.get("centroid_rc") != pixel:
        raise ValueError("Mask centroid does not match mask moments")
    return pixel[0], pixel[1]
