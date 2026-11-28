# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 加载或连接 Cosmos3 推理后端，将其适配到统一 WAM RPC 接口。
"""通过公共 WAM 路由接入现有 Cosmos3 服务。"""

from __future__ import annotations
import argparse
from typing import Any
from omegaconf import OmegaConf
from harnessvla.robots.components.am_facade_base import BaseWAMFacade
from harnessvla.robots.components.cosmos3.adapter import ADAPTERS, make_adapter


class Cosmos3Facade(BaseWAMFacade):
    """复用 RLinf Cosmos3 数据变换与同步 HTTP 传输。"""

    def __init__(self, policy: Any, http_client: Any, *, platform: str, checkpoint: str) -> None:
        model = policy.model_cfg
        if (model.raw_action_dim, model.action_dim, model.action_normalization) != (10, 7, "quantile_rot"):
            raise ValueError("Cosmos3 LIBERO requires rot6d10 to axis-angle7 with quantile_rot statistics")
        if not model.get("action_stats_path") or int(model.num_action_chunks) <= 0:
            raise ValueError("Cosmos3 requires action statistics and a positive action chunk size")
        self._policy = policy
        self._http = http_client
        self._timeout = float(policy.cfg_rollout.get("sglang", {}).get("http_timeout_s", 600))
        metadata, adapter = make_adapter(platform, checkpoint, policy=policy)
        # Cover the native request budget plus encoding and RPC overhead.
        metadata["prediction_timeout_s"] = self._timeout + 30.0
        super().__init__(metadata, adapter=adapter)

    def predict_native(self, request: dict, *, session_id: str | None = None) -> tuple[dict, dict]:
        """通过 RLinf msgpack 客户端发送一次环境请求。"""
        response = self._http.post(self._policy.action_path, request["payload"], msgpack=True, timeout_s=self._timeout)
        return response, request["state"]


def main() -> None:
    """启动 RPC 进程，不接管外部 SGLang 进程。"""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--platform", choices=tuple(ADAPTERS), required=True)
    argument_parser.add_argument("--checkpoint", required=True, help="Identity of the model served by SGLang")
    argument_parser.add_argument("--config", required=True)
    argument_parser.add_argument("--sglang-endpoint", required=True)
    argument_parser.add_argument("--transport", choices=("http", "socket"), default="http")
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=8118)
    argument_parser.add_argument("--parent-watch", action="store_true")
    command_line_options = argument_parser.parse_args()

    from harnessvla.robot_runtime import Cosmos3SGLangAdapter, InferenceHTTPClient

    config = OmegaConf.load(command_line_options.config)
    if config.env.eval.env_type != command_line_options.platform:
        raise ValueError("Cosmos3 configuration must select the requested environment")
    inference_httpclient = InferenceHTTPClient(command_line_options.sglang_endpoint)
    if not inference_httpclient.health():
        raise RuntimeError(f"Cosmos3 SGLang service is not ready: {command_line_options.sglang_endpoint}")
    facade = Cosmos3Facade(
        Cosmos3SGLangAdapter(config, rank=0), inference_httpclient, platform=command_line_options.platform, checkpoint=command_line_options.checkpoint
    )
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
