# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""加载 RLinf/OpenPI 的 π0.5 权重与归一化统计，提供模型推理和状态 RPC。"""

from __future__ import annotations
import argparse
import os
import time
from typing import Any
import numpy as np
import torch
from omegaconf import OmegaConf
from harnessvla.robots.components.am_facade_base import BaseVLAFacade
from harnessvla.utils.project_paths_and_devices import get_pi05_checkpoint_path
from harnessvla.utils.run_logging import get_logger

logger = get_logger("pi05_vla_server")

# Embodiment registry

# NOTE: an embodiment added here must also be registered in the client's
# ``_ENCODE_OBS`` (obs encoding); the two registries are kept in sync manually.
PI05_EMBODIMENTS: dict[str, dict] = {
    "robolab": {
        "num_action_chunks": 15,
        "action_dim": 8,
        "use_proprio": True,
        "num_steps": 10,
        "add_value_head": False,
        "openpi": {
            "task": "eval",
            "config_name": "pi05_droid_polaris",
            "num_images_in_input": 2,
            "action_chunk": 15,
            "action_env_dim": 8,
            "num_steps": 10,
            "model_action_dim": 32,
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "max_token_len": 200,
            "torch_compile": False,
        },
    },
    # End-to-end policy-chain smoke only (real weights, one prediction);
    # simulation task success rates have not yet been established.
    "robodojo": {
        "num_action_chunks": 50,
        "action_dim": 14,
        "use_proprio": True,
        "num_steps": 5,
        "add_value_head": False,
        "openpi": {
            "config_name": "pi05_robodojo_arx_x5",
            "task": "eval",
            "model_action_dim": 32,
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "discrete_state_input": True,
            "torch_compile": False,
            "num_images_in_input": 3,
            "action_chunk": 50,
            "num_steps": 5,
            "action_env_dim": 14,
            "add_value_head": False,
        },
    },
    "dual_franka": {
        "num_action_chunks": 20,
        "action_dim": 20,
        "use_proprio": True,
        "num_steps": 5,
        "add_value_head": False,
        "openpi": {
            "task": "eval",
            "config_name": "pi05_dualfranka_tcp_rot6d",
            "num_images_in_input": 3,
            "action_chunk": 20,
            "num_steps": 5,
            "train_expert_only": False,
            "action_env_dim": 20,
            "add_value_head": False,
            "detach_critic_input": True,
        },
    },
    "libero": {
        "num_action_chunks": 5,
        "action_dim": 7,
        "use_proprio": True,
        "num_steps": 5,
        "add_value_head": False,
        "openpi": {
            "task": "eval",
            "config_name": "pi05_libero",
            "num_images_in_input": 2,
            "action_chunk": 5,
            "num_steps": 5,
            "action_env_dim": 7,
            "add_value_head": False,
        },
    },
    "yam": {
        "num_action_chunks": 30,
        "action_dim": 14,
        "num_steps": 5,
        "precision": "bf16",
        "openpi": {
            "task": "eval",
            "config_name": "pi05_yam_joint",
            "num_images_in_input": 3,
            "model_action_dim": 32,
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "discrete_state_input": True,
        },
    },
}

pi05_robot_platforms: dict[str, str] = {"libero": "LIBERO"}

# Config builder


def build_model_cfg(model_path: str, emb_cfg: dict) -> Any:
    """构造 RLinf OpenPI 模型加载配置。"""
    config = {
        "model_type": "openpi",
        "model_path": model_path,
        "precision": None,
        "pi05": True,
        "is_lora": False,
        "lora_rank": 32,
        "openpi": {
            "task": "eval",
            "model_action_dim": 32,
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "max_token_len": 200,
            "noise_level": 0.5,
            "train_expert_only": True,
            "noise_method": "flow_sde",
            "value_after_vlm": False,
            "value_vlm_mode": "mean_token",
            "detach_critic_input": None,
        },
    }
    # Deep merge: top-level keys override, openpi sub-dict merges into cfg.openpi
    for key, value in emb_cfg.items():
        if key == "openpi":
            config["openpi"].update(value)
        else:
            config[key] = value

    return OmegaConf.create(config)


# VLA facade


class Pi05VLAFacade(BaseVLAFacade):
    """通过 OpenPI 模型提供 Pi0.5 推理服务。"""

    def __init__(self, *, model_path: str, embodiment: str, norm_stats_path: str | None = None, repo_id: str | None = None):
        if embodiment not in PI05_EMBODIMENTS:
            raise ValueError(f"unknown pi05 server embodiment: {embodiment!r}; registered={list(PI05_EMBODIMENTS)}")
        emb_cfg = PI05_EMBODIMENTS[embodiment]
        if embodiment == "dual_franka" and not (repo_id or norm_stats_path):
            raise ValueError("dual_franka requires repo_id or norm_stats_path")
        self._embodiment = embodiment
        super().__init__()

        from harnessvla.robot_runtime import load_openpi_model

        platform = pi05_robot_platforms.get(embodiment)
        if platform is not None:
            os.environ.setdefault("ROBOT_PLATFORM", platform)

        model_cfg = build_model_cfg(model_path=model_path, emb_cfg=emb_cfg)
        if repo_id is not None or norm_stats_path is not None:
            model_cfg.openpi_data = {}
            if repo_id is not None:
                model_cfg.openpi_data.repo_id = repo_id
            if norm_stats_path is not None:
                model_cfg.openpi_data.norm_stats_path = norm_stats_path
        started_at = time.time()
        logger.info("loading Pi0.5 (embodiment=%s, model_path=%s) ...", embodiment, model_cfg["model_path"])
        self._model = load_openpi_model(model_cfg, torch_dtype=None).cuda().eval()
        self._action_chunk = int(model_cfg.openpi.get("action_chunk", model_cfg.num_action_chunks))
        logger.info("model ready in %.1fs", time.time() - started_at)

    def register_rpc_methods(self):
        super().register_rpc_methods()
        self._rpc["vla.status"] = self.get_status
        self._readonly_methods.add("vla.status")
        if self._embodiment == "yam":
            self._rpc["vla.get_model_meta"] = self.get_model_meta
            self._readonly_methods.add("vla.get_model_meta")

    def get_status(self) -> dict:
        """返回预测动作块长度，供客户端校验。"""
        return {"action_chunk": self._action_chunk}

    def get_model_meta(self) -> dict:
        """单独返回 YAM 策略标识。"""
        from environments.real_world.yam.robot_connection_and_control.robot_action_and_state_formats import vla_runtime_contract

        return vla_runtime_contract()

    def predict(self, obs: dict, options: dict | None = None) -> np.ndarray:
        """执行一次推理并返回动作数组。"""
        mode = (options or {}).get("mode", "eval")
        with torch.no_grad():
            actions, _ = self._model.predict_action_batch(obs, mode=mode)
        return (
            actions.detach().cpu().numpy() if (hasattr(actions, "detach") and hasattr(actions, "cpu") and hasattr(actions, "numpy")) else np.asarray(actions)
        ).astype(np.float32)


# CLI entry point


def main() -> None:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--embodiment", required=True, help="Embodiment preset name (e.g. 'libero'); see PI05_EMBODIMENTS")
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", type=str, default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    argument_parser.add_argument("--cuda-device", type=int, default=None, help="GPU device exposed through CUDA_VISIBLE_DEVICES.")
    argument_parser.add_argument("--model-path", default=None, help="Pi0.5 checkpoint (defaults to PI05_CHECKPOINT_PATH env)")
    argument_parser.add_argument(
        "--norm-stats-path",
        default=os.environ.get("PI05_NORM_STATS_PATH"),
        help="norm_stats directory, for presets whose loader needs it (defaults to PI05_NORM_STATS_PATH env)",
    )
    argument_parser.add_argument("--repo-id", default=None, help="SFT dataset repo ID used to locate checkpoint normalization statistics")
    command_line_options = argument_parser.parse_args()

    if command_line_options.cuda_device is not None:
        target = str(command_line_options.cuda_device)
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None and prev != target:
            logger.warning("CUDA_VISIBLE_DEVICES=%s is already set; overriding with --cuda-device=%s", prev, command_line_options.cuda_device)
        os.environ["CUDA_VISIBLE_DEVICES"] = target

    model_path = command_line_options.model_path or get_pi05_checkpoint_path()
    if not model_path:
        raise RuntimeError("PI05_CHECKPOINT_PATH is not set; provide the Pi0.5 checkpoint path via --model-path or the environment.")

    facade = Pi05VLAFacade(
        model_path=model_path,
        embodiment=command_line_options.embodiment,
        norm_stats_path=command_line_options.norm_stats_path,
        repo_id=command_line_options.repo_id,
    )
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
