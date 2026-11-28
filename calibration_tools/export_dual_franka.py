# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 将固定相机标定候选结果导出成 Dual Franka 可用的 easy_handeye YAML。
"""导出兼容 easy_handeye 的双臂相机标定文件。"""

from __future__ import annotations
import argparse
import logging
from pathlib import Path
import numpy as np
import yaml
from calibration_samples_and_transforms import Record, load_candidate, rigid_transform
from scipy.spatial.transform import Rotation


def export(candidate_path: Path, output: Path) -> Record:
    """导出相机到右臂基座变换，禁止覆盖已有文件。"""
    candidate = load_candidate(candidate_path)
    if candidate["calibration_mode"] != "eye_to_hand" or candidate["arm"] != "right":
        raise ValueError("Dual Franka projection requires a fixed-camera eye_to_hand candidate in right_base; wrist and left-base candidates cannot be used")
    matrix = rigid_transform(candidate["T_right_base_camera"])
    parameters = dict(candidate["parameters"])
    if parameters.get("eye_on_hand") is not False or parameters.get("robot_base_frame") != "right_base":
        raise ValueError("Candidate parameters do not describe a fixed camera in right_base")
    values = np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]
    result = {
        "parameters": parameters,
        "transformation": dict(zip(("x", "y", "z", "qx", "qy", "qz", "qw"), map(float, values))),
        "calibration_status": candidate["status"],
        "camera_serial": candidate["camera_serial"],
        "source_candidate": str(candidate_path.resolve()),
    }
    text = yaml.safe_dump(result, sort_keys=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file_handle:
        file_handle.write(text)
    return result


def main() -> None:
    """写入 YAML，不修改当前机器人配置。"""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("candidate", type=Path)
    argument_parser.add_argument("--output", type=Path, required=True)
    command_line_options = argument_parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    export(command_line_options.candidate, command_line_options.output)
    logging.getLogger(__name__).info("Exported %s; validate physically before configuring HarnessVLA to use it", command_line_options.output)


if __name__ == "__main__":
    main()
