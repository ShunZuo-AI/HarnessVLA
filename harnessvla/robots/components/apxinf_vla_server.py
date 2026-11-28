# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""提供 APXInf 动作模型的 RPC 服务和格式适配。"""

from __future__ import annotations
import argparse
import os
import time
from pathlib import Path
from typing import Any
import numpy as np
from harnessvla.robots.components.am_facade_base import BaseVLAFacade
from harnessvla.utils.rpc.main_thread_serve import MainThreadServeMixin
from harnessvla.utils.run_logging import get_logger

logger = get_logger("apxinf_vla_server")

# Embodiment registry: obs decode + policy construction parameters

# 将带批次维度的图像和状态转换为 APXInf 的单帧输入，并映射图像键、状态键和 prompt。

APXINF_EMBODIMENTS: dict[str, dict[str, Any]] = {
    "libero": {
        "policy": "franka_libero",
        "action_chunk": 5,
        "action_dim": 7,
        # LIBERO pi05 checkpoint: 2 views (base + wrist), action_dim=7,
        # no state injection (openpi pi05_libero convention).
        "policy_kwargs": {"action_dim": 7, "discrete_state": False, "num_flow_steps": 5, "action_horizon": 10, "num_views": 2, "norm_dtype": "float64"},
        # Maps HarnessVLA wire keys to APXInf VIEW_SLOTS order.
        # index 0 -> base_0_rgb, index 1 -> left_wrist_0_rgb
        "view_sources": [("main_images", None), ("wrist_images", None)],
    },
    "dual_franka": {
        "policy": "dual_franka_tcp_rot6d",
        "action_chunk": 20,
        "action_dim": 20,
        "policy_kwargs": {"num_flow_steps": 5, "num_views": 3, "action_horizon": 20},
        "view_sources": [("extra_view_images", 0), ("main_images", None), ("extra_view_images", 1)],
    },
    "yam": {
        "policy": "yam_joint",
        "action_chunk": 30,
        "action_dim": 14,
        "policy_kwargs": {"num_flow_steps": 5, "num_views": 3, "action_horizon": 30},
        "view_sources": [("main_images", None), ("extra_view_images", 0), ("extra_view_images", 1)],
    },
}


def apxinf_format_decode(wire_obs: dict[str, Any], embodiment: str, policy) -> dict[str, Any]:
    """将带批次维度的观测转换为 APXInf 输入。"""
    emb_cfg = APXINF_EMBODIMENTS[embodiment]
    view_sources = emb_cfg["view_sources"]
    image_keys = policy.image_keys

    apx_obs: dict[str, Any] = {}

    # Map each view slot to its source wire key.
    for image_key, (wire_key, view_index) in zip(image_keys, view_sources):
        value = wire_obs.get(wire_key)
        if value is None:
            continue
        array = np.asarray(value)
        if view_index is not None:
            array = array[0, view_index]
        elif array.ndim == 4 and array.shape[0] == 1:
            array = array[0]
        apx_obs[image_key] = array.astype(np.uint8)

    # Prompt
    descriptions = wire_obs.get("task_descriptions", [""])
    apx_obs[policy.prompt_key] = str(descriptions[0]) if descriptions else ""

    # State is also needed for action recovery when state tokens are disabled.
    if policy.state_key is not None:
        states = np.asarray(wire_obs.get("states", []), dtype=np.float32)
        if states.ndim == 2:
            states = states[0]
        apx_obs[policy.state_key] = states

    return apx_obs


# VLA facade


class ApxInfVLAFacade(MainThreadServeMixin, BaseVLAFacade):
    """加载 APXInf 策略并在主线程提供预测服务。"""

    def __init__(
        self,
        *,
        model_path: str,
        embodiment: str,
        precision: str = "bf16",
        device: str = "cuda:0",
        tokenizer_path: str | None = None,
        norm_stats_path: str | None = None,
        extra_policy_kwargs: dict[str, Any] | None = None,
    ):
        if embodiment not in APXINF_EMBODIMENTS:
            raise ValueError(f"unknown apxinf server embodiment: {embodiment!r}; registered={list(APXINF_EMBODIMENTS)}")
        self._embodiment = embodiment
        self._action_chunk = APXINF_EMBODIMENTS[embodiment]["action_chunk"]
        stats_path = Path(norm_stats_path) if norm_stats_path else Path(model_path) / "norm_stats.json"
        if not stats_path.is_file():
            raise FileNotFoundError(f"normalization statistics not found: {stats_path}")
        super().__init__()
        try:
            from apxinf_robo.presets import build_robot_policy
        except ImportError as exception:
            raise ImportError(
                "apxinf-robo is not importable. Ensure APXInf-robo, APXInf "
                "and the apxinf_py native binding are installed. "
                "See the APXInf documentation for build instructions."
            ) from exception

        emb_cfg = APXINF_EMBODIMENTS[embodiment]
        policy_kwargs = dict(emb_cfg["policy_kwargs"])
        if extra_policy_kwargs:
            policy_kwargs.update(extra_policy_kwargs)

        started_at = time.time()
        logger.info("loading APXInf policy (embodiment=%s, model_path=%s, precision=%s) ...", embodiment, model_path, precision)
        self._policy = build_robot_policy(
            emb_cfg["policy"], model_path, device=device, precision=precision, tokenizer_path=tokenizer_path, norm_stats=str(stats_path), **policy_kwargs
        )
        if (
            self._policy.action_dim != emb_cfg["action_dim"]
            or self._policy.action_horizon != emb_cfg["policy_kwargs"]["action_horizon"]
            or len(self._policy.image_keys) != len(emb_cfg["view_sources"])
        ):
            self.close()
            raise ValueError(f"loaded policy does not match {embodiment} runtime contract")
        logger.info("APXInf policy ready in %.1fs", time.time() - started_at)
        logger.info(
            "policy metadata: image_keys=%s prompt_key=%s state_key=%s action_dim=%d action_horizon=%d",
            list(self._policy.image_keys),
            self._policy.prompt_key,
            self._policy.state_key,
            self._policy.action_dim,
            self._policy.action_horizon,
        )

    def register_rpc_methods(self) -> None:
        super().register_rpc_methods()
        self._rpc["vla.status"] = self.get_status
        self._readonly_methods.add("vla.status")
        if self._embodiment == "yam":
            self._rpc["vla.get_model_meta"] = self.get_model_meta
            self._readonly_methods.add("vla.get_model_meta")

    def get_model_meta(self) -> dict:
        """返回现有 YAM 运行环境要求的模型契约。"""
        from environments.real_world.yam.robot_connection_and_control.robot_action_and_state_formats import vla_runtime_contract

        return vla_runtime_contract()

    def get_status(self) -> dict:
        """返回可执行动作块长度，与 Pi0.5 服务保持一致。"""
        return {"action_chunk": self._action_chunk}

    def predict(self, obs: dict, options: dict | None = None) -> np.ndarray:
        """返回所选机器人原生单位下的批量动作。"""
        if (options or {}).get("mode", "eval") != "eval":
            raise ValueError("APXInf VLA supports eval mode only")
        apx_obs = apxinf_format_decode(obs, self._embodiment, self._policy)
        predicted_actions = self._policy.infer(apx_obs)
        actions = np.asarray(predicted_actions["actions"], dtype=np.float32)
        expected = (self._policy.action_horizon, self._policy.action_dim)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"invalid APXInf actions: expected finite {expected}, got {actions.shape}")
        return actions[None, : self._action_chunk]

    def close(self) -> None:
        if hasattr(self, "_policy") and self._policy is not None:
            self._policy.close()
            self._policy = None


# CLI entry point


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="APXInf VLA RPC server for HarnessVLA")
    argument_parser.add_argument("--embodiment", required=True, help="Embodiment preset name (e.g. 'libero'); see APXINF_EMBODIMENTS")
    argument_parser.add_argument("--model-path", required=True, help="Path to the checkpoint directory (openpi or APXInf format)")
    argument_parser.add_argument("--precision", default="bf16", choices=["auto", "fp8", "bf16", "int8"], help="Inference precision (default: bf16)")
    argument_parser.add_argument("--device", default="cuda:0", help="CUDA device string (default: cuda:0)")
    argument_parser.add_argument("--tokenizer-path", default=None, help="Path to the SentencePiece tokenizer (if not in checkpoint dir)")
    argument_parser.add_argument("--norm-stats-path", default=None, help="Path to norm_stats.json (if not in checkpoint dir)")
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", type=str, default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    argument_parser.add_argument("--cuda-device", type=int, default=None, help="GPU device exposed through CUDA_VISIBLE_DEVICES.")
    command_line_options = argument_parser.parse_args()

    if command_line_options.cuda_device is not None:
        target = str(command_line_options.cuda_device)
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None and prev != target:
            logger.warning("CUDA_VISIBLE_DEVICES=%s is already set; overriding with --cuda-device=%s", prev, command_line_options.cuda_device)
        os.environ["CUDA_VISIBLE_DEVICES"] = target

    facade = ApxInfVLAFacade(
        model_path=command_line_options.model_path,
        embodiment=command_line_options.embodiment,
        precision=command_line_options.precision,
        device=command_line_options.device,
        tokenizer_path=command_line_options.tokenizer_path,
        norm_stats_path=command_line_options.norm_stats_path,
    )
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
