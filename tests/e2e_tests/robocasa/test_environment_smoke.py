# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证真实仿真启动、观测、动作和重置。

Opt-in runtime contract checks on representative RoboCasa scenes."""

from __future__ import annotations
import os
import numpy as np
import pytest


class DirectRpc:
    def __init__(self, facade) -> None:
        self.facade = facade

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None, timeout_s: float | None = None):
        del timeout_s
        handler = getattr(self.facade, method.removeprefix("env."))
        return handler(*args, **(kwargs or {}))


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "task_name",
    [
        "OpenDrawer",  # Articulated fixture state.
        "NavigateKitchen",  # Mobile-base navigation goal.
        "PickPlaceCounterToCabinet",  # Object placement and containment.
    ],
)
def test_target50_environment_contract(task_name, monkeypatch):
    if os.environ.get("HARNESSVLA_RUN_ROBOCASA_INTEGRATION") != "1":
        pytest.skip("set HARNESSVLA_RUN_ROBOCASA_INTEGRATION=1 to run RoboCasa smoke tests")

    pytest.importorskip("robocasa")
    from environments.simulation.robocasa.robot_connection_and_control.robot_command_client import RoboCasaEnvClient
    from environments.simulation.robocasa.robot_connection_and_control.robot_command_server import RoboCasaEnvFacade, default_cams

    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("ROBOT_PLATFORM", "ROBOCASA")
    monkeypatch.delenv("RLDX_RESET_SEED", raising=False)

    facade = RoboCasaEnvFacade(task_name=task_name, split="target", seed=1, camera_h=64, camera_w=64)
    try:
        assert facade.env.sim is None
        robo_casa_env_client = RoboCasaEnvClient(DirectRpc(facade), expected_meta=facade.get_env_meta())

        assert facade.env.action_dim == 12
        task_language = robo_casa_env_client.get_task_language()
        assert isinstance(task_language, str) and task_language.strip()

        action = np.zeros(12, dtype=np.float64)
        robo_casa_env_client.step(action)
        assert isinstance(robo_casa_env_client.check_success(), bool)

        for camera_name in default_cams:
            rgb = robo_casa_env_client.render_camera(camera_name)
            assert rgb.shape == (64, 64, 3)
            assert np.isfinite(rgb).all()

        nav_rgb, nav_depth = robo_casa_env_client.render_camera("navview", depth=True)
        nav_world = robo_casa_env_client.world_map("navview")
        assert nav_rgb.shape == (64, 64, 3)
        assert nav_depth.shape == (64, 64)
        assert nav_world.shape == (64, 64, 3)
        assert np.isfinite(nav_rgb).all()
        assert np.isfinite(nav_depth).all()
        assert np.isfinite(nav_world).all()
    finally:
        facade.close()


@pytest.mark.timeout(180)
def test_nav_camera_follows_mobile_base(monkeypatch):
    if os.environ.get("HARNESSVLA_RUN_ROBOCASA_INTEGRATION") != "1":
        pytest.skip("set HARNESSVLA_RUN_ROBOCASA_INTEGRATION=1 to run RoboCasa smoke tests")

    pytest.importorskip("robocasa")
    from environments.simulation.robocasa.robot_connection_and_control.robot_command_client import RoboCasaEnvClient
    from environments.simulation.robocasa.robot_connection_and_control.robot_command_server import RoboCasaEnvFacade

    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("ROBOT_PLATFORM", "ROBOCASA")
    monkeypatch.delenv("RLDX_RESET_SEED", raising=False)

    facade = RoboCasaEnvFacade(task_name="OpenDrawer", split="target", seed=1, camera_h=64, camera_w=64)
    try:
        robo_casa_env_client = RoboCasaEnvClient(DirectRpc(facade), expected_meta=facade.get_env_meta())
        base_before = np.asarray(robo_casa_env_client.current_raw_obs["robot0_base_pos"], dtype=np.float64)
        camera_before = np.asarray(robo_casa_env_client.get_camera_meta("navview")["extrinsic_cam2world"], dtype=np.float64)
        image_before = robo_casa_env_client.render_camera("navview").astype(np.float64)

        action = np.zeros(12, dtype=np.float64)
        action[6] = 1.0
        action[7] = 0.2
        action[11] = 1.0
        for _ in range(8):
            robo_casa_env_client.step(action)

        base_after = np.asarray(robo_casa_env_client.current_raw_obs["robot0_base_pos"], dtype=np.float64)
        camera_after = np.asarray(robo_casa_env_client.get_camera_meta("navview")["extrinsic_cam2world"], dtype=np.float64)
        image_after = robo_casa_env_client.render_camera("navview").astype(np.float64)

        assert np.linalg.norm(base_after - base_before) > 1e-4
        assert np.linalg.norm(camera_after - camera_before) > 1e-4
        assert np.mean(np.abs(image_after - image_before)) > 0.1
    finally:
        facade.close()
