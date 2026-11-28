# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为本目录的测试提供 dual_franka_robot_config 等夹具。

Shared fixtures for offline dual-Franka tests."""

from collections.abc import Iterator
from pathlib import Path
import pytest
import yaml
from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import default_config
from environments.real_world.franka.robot_connection_and_control.load_robot_settings import set_robot_config_path


@pytest.fixture
def dual_franka_robot_config(tmp_path: Path) -> Iterator[Path]:
    """将打包配置中的标定路径指向测试样本。"""
    config = yaml.safe_load(default_config.read_text())
    fixtures = Path(__file__).with_name("fixtures")
    config["perception"]["calibration"] = {
        "base_camera": str(fixtures / "third_to_right_base_calib_eye_on_base.yaml"),
        "d455_camera": str(fixtures / "d455_to_right_base_eye_on_base.yaml"),
    }
    config_path = tmp_path / "dual_franka.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    try:
        yield config_path
    finally:
        set_robot_config_path(None)
