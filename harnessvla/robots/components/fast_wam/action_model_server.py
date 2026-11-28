# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 加载或连接 Fast-WAM 推理后端，将其适配到统一 WAM RPC 接口。
"""提供 RLinf LIBERO 或官方 RoboTwin Fast-WAM 推理。"""

from __future__ import annotations
import argparse
from typing import Any
from omegaconf import OmegaConf
from harnessvla.robots.components.am_facade_base import BaseWAMFacade
from harnessvla.robots.components.fast_wam.adapter import ADAPTERS, make_adapter


class FastWAMFacade(BaseWAMFacade):
    """将平台观测连接到模型推理，不创建仿真器。"""

    def __init__(self, model: Any, *, checkpoint: str, platform: str, processor: Any = None, config: Any = None, prompt_template: str = "{task}") -> None:
        options = dict(config.get("inference_options", {})) if config is not None else {}
        if set(options) & {"prompt", "input_image", "proprio", "action_horizon"}:
            raise ValueError("inference_options must not override encoded observations or action_horizon")
        self._model = model
        self._platform = platform
        self._inference_options = {**options, "action_horizon": config.action_horizon} if platform == "robotwin" else {}
        model_metadata, adapter = make_adapter(platform, checkpoint, model=model, processor=processor, config=config, prompt_template=prompt_template)
        super().__init__(model_metadata, adapter=adapter)

    def predict_native(self, request: dict, *, session_id: str | None = None) -> Any:
        """调用 RLinf LIBERO 策略或 RoboTwin 原生推理。"""
        if self._platform == "libero":
            return self._model.predict_action_batch(request, mode="eval")
        import torch

        with torch.no_grad():
            return self._model.infer_action(**request, **self._inference_options)


def load_libero_policy(cfg: Any, checkpoint: str, stats: str, dtype: Any) -> Any:
    """透传原生 RLinf 模型配置并补充部署路径。"""
    from harnessvla.robot_runtime import load_fast_wam_model

    if "execute_steps" in cfg or "inference_options" in cfg:
        raise ValueError("In Fast-WAM LIBERO model YAML, replace execute_steps with num_action_chunks and move inference_options to top-level model fields")
    cfg.model_path = checkpoint
    cfg.dataset_stats_path = stats
    return load_fast_wam_model(cfg, torch_dtype=dtype).eval()


def main() -> None:
    """在配置环境中加载平台对应的 Fast-WAM 模型。"""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--platform", choices=tuple(ADAPTERS), required=True)
    argument_parser.add_argument("--config", required=True, help="LIBERO: RLinf model YAML; RoboTwin: resolved model/processor YAML")
    argument_parser.add_argument("--checkpoint", required=True)
    argument_parser.add_argument("--dataset-stats", required=True)
    argument_parser.add_argument("--device", default="cuda")
    argument_parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    argument_parser.add_argument("--transport", choices=("http", "socket"), default="http")
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=8117)
    argument_parser.add_argument("--parent-watch", action="store_true")
    command_line_options = argument_parser.parse_args()

    import torch

    config = OmegaConf.load(command_line_options.config)
    if command_line_options.platform == "libero":
        model = load_libero_policy(config, command_line_options.checkpoint, command_line_options.dataset_stats, getattr(torch, command_line_options.dtype)).to(
            command_line_options.device
        )
        facade = FastWAMFacade(model, checkpoint=command_line_options.checkpoint, platform=command_line_options.platform)
    else:
        from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from hydra.utils import instantiate

        model = instantiate(config.model, model_dtype=getattr(torch, command_line_options.dtype), device=command_line_options.device)
        model.load_checkpoint(command_line_options.checkpoint)
        model = model.to(command_line_options.device).eval()
        processor = instantiate(config.processor).eval()
        processor.set_normalizer_from_stats(load_dataset_stats_from_json(command_line_options.dataset_stats))
        facade = FastWAMFacade(
            model,
            checkpoint=command_line_options.checkpoint,
            platform=command_line_options.platform,
            processor=processor,
            config=config,
            prompt_template=DEFAULT_PROMPT,
        )
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
