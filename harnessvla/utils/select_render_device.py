# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将请求的 CUDA 设备映射到 MuJoCo/EGL 渲染设备。"""

from __future__ import annotations
import ctypes
import os
from harnessvla.utils.run_logging import get_logger

logger = get_logger("egl")

egl_extensions = 0x3055
EGL_CUDA_DEVICE_NV = 0x323A


def cuda_to_egl_map() -> dict[int, int]:
    """建立 NVIDIA CUDA 序号到 EGL 设备的映射。"""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from mujoco.egl import egl_ext as EGL
    from OpenGL import EGL as GLEGL
    from OpenGL.EGL.EXT.device_base import eglQueryDeviceStringEXT

    # eglQueryDeviceAttribEXT isn't exposed by mujoco.egl; grab the raw pointer.
    process = GLEGL.eglGetProcAddress("eglQueryDeviceAttribEXT")
    if not process:
        raise RuntimeError("eglQueryDeviceAttribEXT unavailable (need EGL_EXT_device_query)")
    query_device_attribute = ctypes.cast(int(process), ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)))

    mapping: dict[int, int] = {}
    for egl_index, dev in enumerate(EGL.eglQueryDevicesEXT()):
        extension = (eglQueryDeviceStringEXT(dev, egl_extensions) or b"").decode(errors="replace")
        if "EGL_NV_device_cuda" not in extension:
            continue  # software / DRM-only — skip
        addr = ctypes.cast(dev, ctypes.c_void_p).value
        val = ctypes.c_ssize_t(-1)
        if query_device_attribute(ctypes.c_void_p(addr), EGL_CUDA_DEVICE_NV, ctypes.byref(val)) == 1:
            if val.value >= 0:
                mapping[int(val.value)] = egl_index
    return mapping


def configure_egl_device(cuda_device: int) -> None:
    """按 CUDA 设备设置 EGL 设备，保留已有显式配置。"""
    existing = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if existing is not None:
        logger.warning("MUJOCO_EGL_DEVICE_ID=%s already set; keeping it (ignoring --cuda-device=%s)", existing, cuda_device)
        return
    cuda_ordinal = cuda_device

    try:
        mapping = cuda_to_egl_map()
    except Exception as e:
        logger.warning("EGL device probe failed (%s); leaving MUJOCO_EGL_DEVICE_ID unset", e)
        return

    egl_index = mapping.get(cuda_ordinal)
    if egl_index is None:
        logger.warning("CUDA device %d has no matching EGL device (map=%s); leaving MUJOCO_EGL_DEVICE_ID unset", cuda_ordinal, mapping)
        return

    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_index)
    if egl_index != cuda_ordinal:
        logger.info("EGL device order != CUDA order: CUDA %d -> EGL %d (set MUJOCO_EGL_DEVICE_ID=%d)", cuda_ordinal, egl_index, egl_index)
    else:
        logger.debug("MUJOCO_EGL_DEVICE_ID=%d (CUDA %d)", egl_index, cuda_ordinal)
