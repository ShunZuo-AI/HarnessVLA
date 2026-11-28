# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""加载 RLDX 模型及图像处理器，提供推理 RPC。"""

import argparse
import os
import numpy as np
from harnessvla.robots.components.am_facade_base import BaseVLAFacade
from harnessvla.utils.rpc.rpc_facade import default_session_timeout_s
from harnessvla.utils.run_logging import get_logger

logger = get_logger("robocasa_vla_server")

# Match the support snapshot in the RoboCasa setup guide and Target50 manifest.
RLDX_BACKBONE_REVISION = "4b9f870d1287e0d38d7eb1445e6d8c60afe66dd7"


def build_processor_image_transforms(processor):
    from rldx.data.augmentations import build_image_transformations_albumentations

    return build_image_transformations_albumentations(
        image_max_area=processor.image_max_area,
        image_resize_m=processor.image_resize_m,
        random_crop_fraction=getattr(processor, "random_crop_fraction", None),
        random_rotation_angle=getattr(processor, "random_rotation_angle", None),
        color_jitter_params=getattr(processor, "color_jitter_params", None),
    )


def normalize_legacy_processor_geometry(processor):
    """补齐旧权重元数据缺失的图像几何配置。"""
    image_max_area = getattr(processor, "image_max_area", None)
    image_resize_m = getattr(processor, "image_resize_m", None)
    if image_max_area is not None and image_resize_m is not None:
        return False

    processor.image_max_area = 65536 if image_max_area is None else image_max_area
    processor.image_resize_m = 32 if image_resize_m is None else image_resize_m
    (processor.train_image_transform, processor.eval_image_transform) = build_processor_image_transforms(processor)
    return True


class RoboCasaVLAFacade(BaseVLAFacade):
    """加载 RLDX 模型并仅公开推理 RPC。"""

    def __init__(self, model_path, *, session_timeout_s=default_session_timeout_s):
        super().__init__(enable_sessions=True, session_timeout_s=session_timeout_s)
        from rldx.data.embodiment_tags import EmbodimentTag
        from rldx.eval.rollout_policy import create_rldx_sim_policy

        self.policy = create_rldx_sim_policy(model_path, EmbodimentTag.GENERAL_EMBODIMENT, "", None, backbone_revision=RLDX_BACKBONE_REVISION)
        if normalize_legacy_processor_geometry(self.policy.policy.processor):
            logger.warning("RLDX checkpoint omitted required image geometry; using image_max_area=65536 and image_resize_m=32")
        mod = self.policy.get_modality_config()
        self._vdi = np.asarray(mod["video"].delta_indices)
        self._hist_maxlen = int(self._vdi.max() - self._vdi.min()) + 2
        print(
            f"[vla_server] policy loaded; video_delta_indices={self._vdi.tolist()} hist_maxlen={self._hist_maxlen} backbone_revision={RLDX_BACKBONE_REVISION}",
            flush=True,
        )

    def register_rpc_methods(self):
        super().register_rpc_methods()
        self._rpc["vla.get_modality_config"] = self.get_modality_config
        self._rpc["vla.predict"] = self.predict
        self._rpc["vla.reset_session"] = self.reset_session
        self._readonly_methods.add("vla.get_modality_config")

    def get_modality_config(self, *, session_id=None):
        return {"video_delta_indices": self._vdi.tolist(), "hist_maxlen": self._hist_maxlen}

    def predict(self, obs_dict, options, *, session_id):
        # 返回 NumPy 数据；会话 ID 只能由 RPC 服务注入，防止覆盖策略记忆隔离标识。
        options = dict(options or {})
        if "session_ids" in options:
            raise ValueError("predict options must not contain 'session_ids'; the server injects the caller's private session id from the RPC facade")
        options["session_ids"] = [session_id]
        actions, info = self.policy.get_action(obs_dict, options=options)
        return actions

    def reset_session(self, *, session_id):
        """重置当前会话的 RLDX 记忆和 RTC，保留会话连接。"""
        self.policy.reset({"session_ids": [session_id]})
        return {"ok": True}

    def _on_session_drop(self, session_id):
        self.policy.reset({"session_ids": [session_id]})


def main():
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        os.environ.setdefault("RLDX_ATTN_IMPL", "sdpa")

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", type=str, default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    argument_parser.add_argument("--cuda-device", type=int, default=None, help="GPU device exposed through CUDA_VISIBLE_DEVICES.")
    argument_parser.add_argument("--model-path", required=True, help="RLDX checkpoint path")
    argument_parser.add_argument("--session-timeout-s", type=float, default=3600.0, help="session idle-timeout in seconds (default: 3600)")
    argument_parser.add_argument("--session-sweep-s", type=float, default=60.0, help="period (s) to sweep idle-expired sessions; must be > 0 (default: 60)")
    command_line_options = argument_parser.parse_args()

    if command_line_options.cuda_device is not None:
        # 策略内部固定使用 cuda:0，通过 CUDA_VISIBLE_DEVICES 选择物理 GPU。
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None:
            logger.warning("CUDA_VISIBLE_DEVICES=%s is already set; overriding with --cuda-device=%s", prev, command_line_options.cuda_device)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(command_line_options.cuda_device)

    facade = RoboCasaVLAFacade(command_line_options.model_path, session_timeout_s=command_line_options.session_timeout_s)
    facade.serve(
        transport=command_line_options.transport,
        host=command_line_options.host,
        port=command_line_options.port,
        parent_watch=command_line_options.parent_watch,
        session_sweep_s=command_line_options.session_sweep_s,
    )


if __name__ == "__main__":
    main()
