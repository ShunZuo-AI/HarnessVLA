# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证探索时采集的观测。

Operator evidence must refresh without invoking reset or step."""

import sys
from types import ModuleType, SimpleNamespace
import numpy as np
import pytest
from environments.real_world.dual_franka.robot_connection_and_control.robot_command_server import build_robot_worker_class


def test_worker_reads_before_reset_and_refreshes_cached_frames(monkeypatch):
    for name, attrs in {
        "rlinf.envs.real.env": {"RealWorldEnv": object},
        "rlinf.robotics.parts.cameras": {"Camera": object, "CameraInfo": object},
        "rlinf.scheduler": {"Worker": object},
        "environments.real_world.franka.robot_observations.arm_camera_observations": {"realsense_color_intrinsics": lambda camera: {}},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    cls = build_robot_worker_class()
    worker = cls.__new__(cls)
    camera_reads = []

    def raw_observation():
        camera_reads.append(True)
        return {"main_images": np.full((4, 4, 3), len(camera_reads), dtype=np.uint8)}

    raw = SimpleNamespace(config=SimpleNamespace(is_dummy=True), _get_observation=raw_observation)
    raw.unwrapped = raw
    worker.env = SimpleNamespace(
        env=SimpleNamespace(envs=[raw], call=lambda *args: [lambda: {}]),
        _wrap_obs=lambda obs: obs,
        reset=lambda: pytest.fail("reading evidence must not reset"),
        step=lambda *args, **kwargs: pytest.fail("reading evidence must not move"),
    )
    worker.last_obs = None
    worker.capture_perception_camera_snapshot = lambda: {"raw_frames": {}, "raw_depths": {}}
    first = worker.get_observation()
    second = worker.get_observation()
    assert len(camera_reads) == 2
    assert np.all(first["main_images"] == 1)
    assert np.all(second["main_images"] == 2)
    assert first["main_images"].shape == (4, 4, 3)
