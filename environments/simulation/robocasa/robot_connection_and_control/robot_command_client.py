# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robocasa 接入，通过 RPC 连接环境服务，转发观测、重置和动作请求。"""

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from harnessvla.environment_runtime.env_client_base import BaseEnvClient

if TYPE_CHECKING:
    from harnessvla.utils.rpc import RpcClient

cam_alias = {
    "agentview": "robot0_agentview_left",
    "agentview_left": "robot0_agentview_left",
    "agentview_right": "robot0_agentview_right",
    "wrist": "robot0_eye_in_hand",
    "eye_in_hand": "robot0_eye_in_hand",
    "robot0_eye_in_hand": "robot0_eye_in_hand",
    "robot0_agentview_left": "robot0_agentview_left",
    "robot0_agentview_right": "robot0_agentview_right",
    "navview": "mobilebase0_navview",  # base-mounted forward-down floor/nav camera
    "mobilebase0_navview": "mobilebase0_navview",
}


class RoboCasaEnvClient(BaseEnvClient):
    rpc_timeouts_s = {**BaseEnvClient.rpc_timeouts_s, "env.grasp_contact": 10.0}

    def __init__(self, client: RpcClient, *, expected_meta: dict):
        super().__init__(client, expected_meta=expected_meta)
        self.camera_h = expected_meta["camera_h"]
        self.camera_w = expected_meta["camera_w"]

    def _resolve_cam(self, name):
        return cam_alias.get(name, name)

    def reset(self):
        self.last_obs = self._client.call("env.reset", timeout_s=self.rpc_timeouts_s["env.reset"])
        return self.last_obs

    def step(self, flat_action):
        rpc_response = self._client.call("env.step", args=(flat_action,), timeout_s=self.rpc_timeouts_s["env.step"])
        self.last_obs = rpc_response[0]
        return rpc_response

    def check_success(self):
        return self._client.call("env.check_success", timeout_s=self.rpc_timeouts_s["default"])

    @property
    def terminated(self):
        return self.check_success()

    @property
    def current_raw_obs(self):
        return self.last_obs

    @property
    def eef_pos(self):
        return np.array(self.last_obs["robot0_eef_pos"], dtype=np.float64)

    @property
    def eef_quat(self):
        return np.array(self.last_obs["robot0_eef_quat"], dtype=np.float64)

    @property
    def gripper_qpos(self):
        return np.array(self.last_obs.get("robot0_gripper_qpos", []), dtype=np.float64)

    def get_success_criteria_text(self):
        return self._client.call("env.get_success_criteria_text", timeout_s=self.rpc_timeouts_s["default"])

    def get_task_progress(self):
        return self._client.call("env.get_task_progress", timeout_s=self.rpc_timeouts_s["default"])

    def render_camera(self, camera_name, height=None, width=None, depth=False):
        """将图像翻转为左上角原点，与世界坐标图对齐。"""
        camera = self._resolve_cam(camera_name)
        h = height or self.camera_h
        w = width or self.camera_w
        if depth:
            rgb, real = super().render_camera(camera, height=h, width=w, depth=True)
            return rgb[::-1], real[::-1]
        return super().render_camera(camera, height=h, width=w, depth=False)[::-1]

    def get_camera_meta(self, camera_name, height=None, width=None):
        camera = self._resolve_cam(camera_name)
        h = height or self.camera_h
        w = width or self.camera_w
        return super().get_camera_meta(camera, height=h, width=w)

    def world_map(self, camera_name, height=None, width=None):
        """返回与图像逐像素对齐的米制世界坐标。"""
        camera = self._resolve_cam(camera_name)
        h = height or self.camera_h
        w = width or self.camera_w
        _, z_native = super().render_camera(camera, height=h, width=w, depth=True)  # metric depth, bottom-up
        z = z_native[::-1]  # -> top-down
        pixel_to_world = self._client.call(
            "env.get_camera_transform", kwargs={"camera_name": camera, "height": h, "width": w}, timeout_s=self.rpc_timeouts_s["default"]
        )
        rows, columns = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        homog = np.stack([columns * z, rows * z, z, np.ones_like(z)], axis=-1)  # HxWx4
        world = homog @ pixel_to_world.T  # HxWx4
        return world[..., :3]  # top-down, aligned with rgb

    def world_xyz_at(self, camera_name, row, col, height=None, width=None):
        return self.world_map(camera_name, height, width)[row, col]

    def grasp_contact(self):
        return self._client.call("env.grasp_contact", timeout_s=self.rpc_timeouts_s["env.grasp_contact"])

    def reassemble_env_action(self, unmap_result):
        return self._client.call("env.reassemble_env_action", args=(unmap_result,), timeout_s=self.rpc_timeouts_s["default"])
