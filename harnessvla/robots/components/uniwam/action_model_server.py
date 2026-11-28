# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 加载或连接 UniWAM 推理后端，将其适配到统一 WAM RPC 接口。
"""通过统一 WAM RPC 提供官方 UniWAM 策略。"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
import numpy as np
from harnessvla.robots.components.am_facade_base import BaseWAMFacade
from harnessvla.robots.components.uniwam.adapter import make_adapter
from harnessvla.robots.components.uniwam.runtime_config import validate_options


class UniWAMFacade(BaseWAMFacade):
    """在 RPC 写锁内为每次请求重建策略历史。"""

    def __init__(self, policy: Any, reset_policy: Callable[[Any], None], *, checkpoint: str = "", platform: str = "robotwin"):
        self._policy = policy
        self._reset_policy = reset_policy
        metadata, adapter = make_adapter(platform, checkpoint)
        super().__init__(metadata, adapter=adapter)

    def predict_native(self, obs: dict[str, Any], *, session_id: str | None = None) -> np.ndarray:
        """只使用已执行动作历史，不复用上次预测。"""
        self._reset_policy(self._policy)
        for state in obs["history"]:
            self._policy.record_executed_qpos({"joint_action": {"vector": state}})
        self._policy.set_instruction(obs["instruction"])
        self._policy.update_obs(obs)
        return self._policy.get_action()

    def reset_native(self, *, session_id: str | None = None) -> None:
        """回合重置时清空官方策略缓存。"""
        self._reset_policy(self._policy)


def main() -> None:
    """在指定模型环境中加载官方部署实现。"""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--checkpoint", required=True)
    argument_parser.add_argument("--platform", choices=("robotwin",), default="robotwin")
    argument_parser.add_argument("--transport", choices=("http", "socket"), default="http")
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=8118)
    argument_parser.add_argument("--parent-watch", action="store_true")
    command_line_options = argument_parser.parse_args()
    validate_options(argparse.Namespace(am_checkpoint=command_line_options.checkpoint))
    root = Path(command_line_options.checkpoint).expanduser().resolve()
    sys.path.insert(0, str((root / "policy").resolve()))
    from deploy_policy import get_model, reset_model

    policy = get_model({
        "ckpt_setting": str((root / "checkpoint/pytorch_model").resolve()),
        "wan_path": str((root / "wan").resolve()),
        "vlm_path": str((root / "vlm").resolve()),
        "inference_mode": "history_flow",
        "num_inference_timesteps": 4,
    })
    UniWAMFacade(policy, reset_model, checkpoint=str(root), platform=command_line_options.platform).serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
