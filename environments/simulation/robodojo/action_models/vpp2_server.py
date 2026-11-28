# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 加载官方 VPP2 策略与资源，通过 RPC 提供动作预测。
"""为官方 RoboDojo VPP2 八帧历史策略提供 RPC。"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from harnessvla.robots.components.am_facade_base import BaseVLAFacade


def model_paths(model_path: str | Path | None) -> dict[str, Path]:
    """解析资源根目录，保留官方权重目录布局。"""
    if not model_path:
        raise ValueError("Set --am-checkpoint / VPP2_MODEL_PATH or --am-endpoint")
    root = Path(model_path).expanduser().resolve()
    bundle = root / "checkpoints" / "joint2b_s100000"
    paths = {
        "policy_dir": root / "policy" / "src",
        "checkpoint_path": bundle / "action.pt",
        "video_checkpoint_path": bundle / "video.pt",
        "dataset_stats_path": bundle / "dataset_stats.json",
        "wan_model_dir": root / "checkpoints" / "Wan2.1-I2V-14B-480P",
    }
    for path in (*paths.values(), paths["policy_dir"] / "vpp2" / "policy.py"):
        if not path.exists():
            raise FileNotFoundError(f"VPP2 resource missing: {path}")
    return paths


class VPP2Facade(BaseVLAFacade):
    """仅共享权重，每个请求独立提供历史和种子。"""

    def __init__(self, policy):
        self._policy = policy
        super().__init__()

    def predict(self, obs: dict, options=None) -> np.ndarray:
        """在 RPC 写锁内执行官方预处理与推理。"""
        import torch
        from vpp2.data import DEFAULT_PROMPT
        from vpp2.policy import _normalized_to_uint8, _uint8_to_normalized

        if options is not None:
            raise ValueError("VPP2 predict does not accept options")
        instruction = obs["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        index = obs["inference_index"]
        if type(index) is not int or index < 0:
            raise ValueError("inference_index must be a nonnegative integer")
        state = np.asarray(obs["state"], dtype=np.float32)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("state must be finite EE16 proprioception")
        history = obs["history"]
        if len(history) != 9:
            raise ValueError("history must contain the anchor and eight sampled frames")
        policy = self._policy
        frames = []
        for views in history:
            if len(views) != 3:
                raise ValueError("each history frame requires head, left and right RGB")
            images = {}
            for name, rgb in zip(("head_camera", "left_camera", "right_camera"), views):
                rgb = np.asarray(rgb)
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                    raise ValueError("history images must be uint8 HWC RGB")
                images[name] = {"rgb": rgb}
            image = policy._compose_observation_image({"observation": images})
            frames.append(_normalized_to_uint8(image))
        # Official history passes through CPU uint8, but the latest image does not.
        condition = _uint8_to_normalized(frames).unsqueeze(0).to(image)
        seed = policy.base_seed + index
        with torch.no_grad():
            prediction = policy.model.infer_action(
                prompt=DEFAULT_PROMPT.format(task=instruction),
                input_image=image,
                action_horizon=policy.action_horizon,
                proprio=policy._normalize_state(state),
                condition_video=condition.contiguous(),
                negative_prompt=policy.negative_prompt,
                text_cfg_scale=policy.text_cfg_scale,
                num_inference_steps=policy.num_inference_steps,
                sigma_shift=policy.sigma_shift,
                seed=seed,
                video_seed=seed + policy.video_seed_offset,
                rand_device=policy.rand_device,
                tiled=policy.tiled,
                num_video_frames=policy.num_video_frames,
                return_one_step_video=False,
                return_full_video=False,
                full_video_num_inference_steps=None,
            )
        return policy._denormalize_action(prediction["action"])[0]


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--model-path", required=True)
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, required=True)
    argument_parser.add_argument("--parent-watch", action="store_true")
    command_line_options = argument_parser.parse_args()
    paths = model_paths(command_line_options.model_path)
    sys.path.insert(0, str(paths.pop("policy_dir")))
    from vpp2.policy import get_model

    policy = get_model({key: str(value) for key, value in paths.items()})
    VPP2Facade(policy).serve(transport="socket", host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch)


if __name__ == "__main__":
    main()
