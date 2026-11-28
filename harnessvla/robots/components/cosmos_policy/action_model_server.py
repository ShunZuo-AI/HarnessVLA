# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 加载或连接 Cosmos Policy 推理后端，将其适配到统一 WAM RPC 接口。
"""在独立环境中提供 Cosmos Policy RPC 服务。"""
# As cosmos-policy has checkpoints only for LIBERO, this code is LIBERO-specific.

from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Any
from harnessvla.robots.components.am_facade_base import BaseWAMFacade
from harnessvla.robots.components.cosmos_policy.adapter import make_adapter
from harnessvla.utils.run_logging import get_logger

logger = get_logger("cosmos_policy_server")
default_checkpoint = "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"


def resolve_cosmos_checkpoint(checkpoint: str) -> str:
    """从官方本地下载目录解析策略权重。"""
    root = Path(checkpoint).expanduser()
    if not root.is_dir():
        return str(root)
    weights = root / "Cosmos-Policy-LIBERO-Predict2-2B.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing Cosmos Policy checkpoint: {weights}")
    return str(weights)


class CosmosPolicyFacade(BaseWAMFacade):
    """持有官方 LIBERO 策略并串行执行推理。"""

    def __init__(
        self,
        *,
        checkpoint: str = default_checkpoint,
        platform: str = "libero",
        dataset_stats: str | None = None,
        text_embeddings: str | None = None,
        denoising_steps: int = 5,
        seed: int = 1,
        predict_future: bool = False,
        cached_instructions_only: bool = False,
    ) -> None:
        if denoising_steps <= 0:
            raise ValueError("denoising_steps must be positive")
        checkpoint = resolve_cosmos_checkpoint(checkpoint)
        model_metadata, adapter = make_adapter(platform, checkpoint, predict_future=predict_future)
        # Cosmos pins its own Torch/Transformers stack. Keep imports in its worker.
        from cosmos_policy.experiments.robot import cosmos_utils
        from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig
        from cosmos_policy.utils.utils import set_seed_everywhere

        root = str(Path(checkpoint).parent) if Path(checkpoint).is_file() else checkpoint
        dataset_stats = dataset_stats or f"{root}/libero_dataset_statistics.json"
        text_embeddings = text_embeddings or f"{root}/libero_t5_embeddings.pkl"
        self._predict_future = predict_future
        self._cached_instructions_only = cached_instructions_only
        self._cfg = PolicyEvalConfig(
            config="cosmos_predict2_2b_480p_libero__inference_only",
            ckpt_path=checkpoint,
            dataset_stats_path=dataset_stats,
            t5_text_embeddings_path=text_embeddings,
            num_denoising_steps_action=denoising_steps,
            seed=seed,
        )
        set_seed_everywhere(seed)
        self._dataset_stats = cosmos_utils.load_dataset_stats(dataset_stats)
        cosmos_utils.init_t5_text_embeddings_cache(text_embeddings)
        self._text_embeddings = cosmos_utils.t5_text_embeddings_cache
        self._model, config = cosmos_utils.get_model(self._cfg)
        if config.dataloader_train.dataset.chunk_size != self._cfg.chunk_size:
            raise ValueError("Cosmos Policy checkpoint must use 16-action chunks")
        self._get_action = cosmos_utils.get_action
        model_metadata["metadata"]["cached_instructions_only"] = cached_instructions_only
        super().__init__(model_metadata, adapter=adapter)

    def predict_native(self, request: dict, *, session_id: str | None = None) -> dict[str, Any]:
        """调用官方策略生成一个 16×7 原生动作块。"""
        instruction = request["instruction"]
        if self._cached_instructions_only and instruction not in self._text_embeddings:
            raise ValueError("instruction is not present in the precomputed T5 embedding cache")
        return self._get_action(
            self._cfg,
            self._model,
            self._dataset_stats,
            request["observation"],
            instruction,
            seed=self._cfg.seed,
            num_denoising_steps_action=self._cfg.num_denoising_steps_action,
            generate_future_state_and_value_in_parallel=self._predict_future,
        )


def main() -> None:
    """在官方 Cosmos Policy 环境中启动模型服务。"""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--checkpoint", default=default_checkpoint)
    argument_parser.add_argument("--platform", choices=("libero",), default="libero")
    argument_parser.add_argument("--dataset-stats")
    argument_parser.add_argument("--text-embeddings")
    argument_parser.add_argument("--denoising-steps", type=int, default=5)
    argument_parser.add_argument("--seed", type=int, default=1)
    argument_parser.add_argument("--predict-future", action="store_true")
    argument_parser.add_argument("--cached-instructions-only", action="store_true")
    argument_parser.add_argument("--parent-watch", action="store_true")
    argument_parser.add_argument("--cuda-device", type=int, default=None)
    argument_parser.add_argument("--transport", choices=("http", "socket"), default="http")
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=8116)
    command_line_options = argument_parser.parse_args()
    if command_line_options.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(command_line_options.cuda_device)
    os.environ["DETERMINISTIC"] = "True"
    facade = CosmosPolicyFacade(
        checkpoint=command_line_options.checkpoint,
        platform=command_line_options.platform,
        dataset_stats=command_line_options.dataset_stats,
        text_embeddings=command_line_options.text_embeddings,
        denoising_steps=command_line_options.denoising_steps,
        seed=command_line_options.seed,
        predict_future=command_line_options.predict_future,
        cached_instructions_only=command_line_options.cached_instructions_only,
    )
    logger.info("Cosmos Policy ready on %s://%s:%s", command_line_options.transport, command_line_options.host, command_line_options.port)
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
