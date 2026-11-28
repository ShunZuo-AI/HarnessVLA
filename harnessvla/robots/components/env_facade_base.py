# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""环境服务端基类，定义并注册环境 RPC 接口。"""

from __future__ import annotations
from harnessvla.utils.rpc import RpcFacade


class BaseEnvFacade(RpcFacade):
    """提供统一环境服务接口，观测缓存由客户端管理。"""

    def __init__(self):
        # server side does not cache obs / terminated — only the client caches
        super().__init__()
        self.register_rpc_methods()

    def get_env_meta(self) -> dict:
        """返回启动配置快照，供客户端核对服务配置。"""
        raise NotImplementedError

    def register_rpc_methods(self):
        """注册子类扩展的 RPC 方法。"""
        # 查询和动作分别注册，调度器可以从同一份声明识别可并行的查询。
        queries = {
            "env.get_env_meta": self.get_env_meta,
            "env.get_action_spec": self.get_action_spec,
            "env.get_task_language": self.get_task_language,
            "env.get_camera_meta": self.get_camera_meta,
            "env.render_camera": self.render_camera,
        }
        self._rpc.update(queries)
        self._readonly_methods.update(queries)
        self._rpc.update({"env.reset": self.reset, "env.step": self.step, "env.chunk_step": self.chunk_step})

    def get_action_spec(self) -> dict:
        """返回直接控制使用的原生动作布局和边界。"""
        raise NotImplementedError("this environment does not expose direct-action specifications")

    def reset(self, *args, **kwargs):
        """重置环境并返回初始观测与附加信息。"""
        raise NotImplementedError

    def step(self, *args, **kwargs):
        """执行单步动作并返回环境结果。"""
        raise NotImplementedError

    def chunk_step(self, *args, **kwargs):
        """批量执行动作并返回环境结果。"""
        raise NotImplementedError

    def get_camera_meta(self, *args, **kwargs):
        raise NotImplementedError

    def render_camera(self, *args, **kwargs):
        raise NotImplementedError

    def get_task_language(self, *args, **kwargs):
        raise NotImplementedError
