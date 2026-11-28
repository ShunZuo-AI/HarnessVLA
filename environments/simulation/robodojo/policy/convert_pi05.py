# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 RoboDojo 官方 π0.5 JAX 权重转换为 RLinf 推理格式。"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
from harnessvla.utils.run_logging import get_logger

logger = get_logger("robodojo.convert_pi05")


def unwrap_values(tree: Any) -> Any:
    if isinstance(tree, dict):
        if set(tree) == {"value"}:
            return unwrap_values(tree["value"])
        return {key: unwrap_values(value) for key, value in tree.items()}
    return tree


def convert_checkpoint(checkpoint_dir: Path, output_dir: Path) -> None:
    """转换 NNX 参数并保留官方归一化统计，已有目标权重时拒绝覆盖。"""
    from harnessvla.robot_runtime import (
        convert_llm,
        convert_projections,
        convert_siglip,
        copy_norm_stats,
        load_jax_parameters,
        save_safetensors,
        write_config_json,
    )

    normalization_stats_path = checkpoint_dir / "assets/arx_x5_sim/norm_stats.json"
    if not normalization_stats_path.is_file():
        raise FileNotFoundError(f"RoboDojo normalization statistics missing: {normalization_stats_path}")
    if (output_dir / "model.safetensors").exists():
        raise FileExistsError(f"Pi0.5 output weights already exist: {output_dir}")
    # 官方 NNX 参数叶节点由 value 字典包裹，转换前需去掉这层容器。
    jax_parameters = unwrap_values(load_jax_parameters(checkpoint_dir))
    converted_weights = {}
    for component_weights in (convert_siglip(jax_parameters), convert_llm(jax_parameters, True), convert_projections(jax_parameters, True)):
        converted_weights.update({key: value.contiguous() for key, value in component_weights.items()})
    save_safetensors(converted_weights, output_dir / "model.safetensors")
    write_config_json(
        {
            "action_dim": 32,
            "action_horizon": 50,
            "max_token_len": 200,
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "pi05": True,
            "pcd": False,
            "dtype": "bfloat16",
        },
        output_dir,
    )
    copy_norm_stats(normalization_stats_path, output_dir / "RoboDojo/arx_x5/norm_stats.json")
    logger.info("Converted RoboDojo Pi0.5 checkpoint: %s", output_dir)


def main() -> None:
    """输入目录须包含官方 params 与 assets 子目录。"""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--checkpoint-dir", type=Path, required=True)
    argument_parser.add_argument("--output-dir", type=Path, required=True)
    command_line_options = argument_parser.parse_args()
    convert_checkpoint(command_line_options.checkpoint_dir.expanduser(), command_line_options.output_dir.expanduser())


if __name__ == "__main__":
    main()
