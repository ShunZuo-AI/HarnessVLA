# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证机器人注册、参数配置与运行入口。

Offline tests for Franka config loading and gym registration."""

from __future__ import annotations
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import gymnasium as gym
import numpy as np
from environments.real_world.franka.robot_connection_and_control.load_robot_settings import load_runtime_config


def test_franka_uses_harnessvla_owned_robot_config(fake_rlinf_realworld_modules):
    config_path = Path(__file__).parents[4] / "environments/real_world/franka/robot_connection_and_control/robot_settings.example.yaml"
    runtime_config = load_runtime_config(config_path, task_description="test task")
    config = runtime_config.rlinf

    assert config.env.eval.init_params.id == "HarnessVLAFrankaEnv-v1"
    assert config.env.eval.override_cfg.task_description == "test task"
    hardware = config.cluster.node_groups[0].hardware.configs[0]
    assert hardware["backend"] == "franky"
    assert hardware["realtime_config"] == "ignore"


def test_harnessvla_franka_registration_exists(fake_rlinf_realworld_modules):
    from environments.real_world.franka.robot_observations.arm_camera_observations import register_harnessvla_franka_env

    register_harnessvla_franka_env()
    assert gym.spec("HarnessVLAFrankaEnv-v1") is not None


def test_live_camera_observation_refreshes_rlinf_camera_cache(fake_rlinf_realworld_modules):
    from environments.real_world.franka.robot_observations.arm_camera_observations import HarnessVLAFrankaEnv

    environment = HarnessVLAFrankaEnv.__new__(HarnessVLAFrankaEnv)
    environment.config = SimpleNamespace(is_dummy=False)
    state = object()
    frames = {"wrist_1": np.ones((4, 5, 3), dtype=np.uint8)}
    depths = {"wrist_1": np.ones((4, 5), dtype=np.float32)}
    calls = []

    def read_robot():
        calls.append("read")
        return state

    environment._read_robot = read_robot
    environment._get_observation = lambda: {"frames": frames, "depths": depths}

    assert environment.get_live_camera_observation() == (frames, depths)
    assert environment._franka_state is state
    assert calls == ["read"]


def test_camera_metadata_matches_current_rlinf_crop(fake_rlinf_realworld_modules, monkeypatch):
    from environments.real_world.franka.robot_observations.arm_camera_observations import HarnessVLAFrankaEnv
    from harnessvla.robot_runtime import RealSenseCamera

    info = SimpleNamespace(name="wrist_1", serial_number="camera-1", camera_type="realsense", resolution=(640, 480), crop_region=None, enable_depth=True)
    intrinsics = SimpleNamespace(width=640, height=480, fx=600.0, fy=600.0, ppx=320.0, ppy=240.0, model="brown_conrady", coeffs=[0.1, 0.2, 0.3, 0.4, 0.5])
    video_profile = SimpleNamespace(get_intrinsics=lambda: intrinsics)
    video_profile.as_video_stream_profile = lambda: video_profile
    color_stream = object()
    profile = SimpleNamespace(get_stream=lambda stream: video_profile if stream is color_stream else None)
    realsense = ModuleType("pyrealsense2")
    realsense.stream = SimpleNamespace(color=color_stream)
    monkeypatch.setitem(sys.modules, "pyrealsense2", realsense)

    camera = RealSenseCamera()
    camera.camera_info = info
    camera.depth_scale = 0.001
    camera.profile = profile
    environment = HarnessVLAFrankaEnv.__new__(HarnessVLAFrankaEnv)
    environment._cameras = {"wrist_1": camera}
    environment.config = SimpleNamespace(enable_camera_depth=True)
    environment.observation_space = {"frames": {"wrist_1": SimpleNamespace(shape=(128, 128, 3))}}

    camera_metadata = environment.get_camera_metadata()

    assert camera_metadata["depth_unit"] == "m"
    assert camera_metadata["cameras"]["wrist_1"]["crop_bounds_xyxy"] == [80, 0, 560, 480]
    assert camera_metadata["cameras"]["wrist_1"]["output_resolution"] == [128, 128]
    assert camera_metadata["cameras"]["wrist_1"]["raw_color_intrinsics"] == {
        "width": 640,
        "height": 480,
        "fx": 600.0,
        "fy": 600.0,
        "ppx": 320.0,
        "ppy": 240.0,
        "distortion_model": "brown_conrady",
        "coeffs": [0.1, 0.2, 0.3, 0.4, 0.5],
    }
    assert camera_metadata["cameras"]["wrist_1"]["intrinsic_K"] == [[160.0, 0.0, 64.0], [0.0, 160.0, 64.0], [0.0, 0.0, 1.0]]
