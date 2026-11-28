# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# yam 接入，创建并持有机器人/仿真环境，将环境操作暴露为 RPC 服务。
"""为现有 YAM 运行环境提供控制机 RPC 边界。"""

from __future__ import annotations
import argparse
import logging
import threading
from environments.real_world.yam.robot_connection_and_control import load_robot_settings as runtime_config
from environments.real_world.yam.robot_connection_and_control.robot_action_and_state_formats import env_runtime_contract
from environments.real_world.yam.robot_tasks.robot_task_descriptions import task_instructions
from harnessvla.environment_runtime.env_facade_base import BaseEnvFacade


class YamEnvFacade(BaseEnvFacade):
    """串行执行状态修改；故障清除和重新使能由操作员负责。"""

    def __init__(self, env, *, metadata=None):
        self._env = env
        self._metadata = metadata or env_runtime_contract(task_id=env.task_id)
        super().__init__()

    def register_rpc_methods(self):
        super().register_rpc_methods()
        self._rpc.update({
            "env.observe": self.observe,
            "env.is_started": self.is_started,
            "env.plan_arm_path": self.plan_arm_path,
            "env.request_stop": self.request_stop,
            "env.read_control_state": self.read_control_state,
            "env.control_step": self.control_step,
            "env.reset_to_configured_qpos": self.reset_to_configured_qpos,
            "env.recover_up": self.recover_up,
            "env.release_gripper": self.release_gripper,
        })
        # Camera snapshots and FK share state; serialize them with execution.
        self._readonly_methods.difference_update({"env.render_camera", "env.get_camera_meta"})

    def _dispatch(self, method, args, kwargs, *, session_id=None):
        # Never wait behind a motion chunk just to signal cancellation. This
        # path sets an Event; all CAN writes, including hold(), stay on writer.
        if method == "env.request_stop":
            return self.request_stop()
        if method == "shutdown":
            # Home must succeed while the RPC server is still alive, so an
            # operator can retry a failed shutdown without losing motor output.
            with self._dispatch_lock.write():
                self.close()
                self._shutdown_event.set()
            return {"ok": True}
        return super()._dispatch(method, args, kwargs, session_id=session_id)

    def get_env_meta(self):
        return dict(self._metadata)

    def is_started(self):
        return self._env.is_started()

    def observe(self):
        return self._env.observe()

    def read_control_state(self):
        return self._env.read_control_state()

    def control_step(self, action, *, expected_episode_id=None):
        return self._env.control_step(action, expected_episode_id=expected_episode_id)

    def reset(self, *, seed=None, options=None):
        return self._env.reset(seed=seed, options=options)

    def step(self, action, *, action_type="qpos", expected_episode_id=None):
        return self._env.step(action, action_type=action_type, expected_episode_id=expected_episode_id)

    def chunk_step(self, actions, *, action_type="qpos", return_all_frames=False, expected_episode_id=None):
        return self._env.chunk_step(actions, action_type=action_type, return_all_frames=return_all_frames, expected_episode_id=expected_episode_id)

    def render_camera(self, camera_name, *, depth=False):
        return self._env.render_camera(camera_name, depth=depth)

    def get_camera_meta(self, camera_name):
        return self._env.get_camera_meta(camera_name)

    def get_task_language(self):
        return self._env.get_task_language()

    def plan_arm_path(self, arm, target_pose):
        return self._env.plan_arm_path(arm, target_pose)

    def request_stop(self):
        self._env.request_stop()
        return {"stop_requested": True, "hold_confirmed": False}

    def release_gripper(self, arm, *, expected_episode_id):
        return self._env.release_gripper(arm, expected_episode_id=expected_episode_id)

    def recover_up(self, arm, distance_m=0.04, *, expected_episode_id):
        return self._env.recover_up(arm, distance_m, expected_episode_id=expected_episode_id)

    def reset_to_configured_qpos(self):
        return self._env.reset_to_configured_qpos()

    def close(self):
        self._env.close()


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "--robot-config", default=None, help="YAM robot YAML (defaults to environments/real_world/yam/robot_connection_and_control/robot_settings.example.yaml)"
    )
    argument_parser.add_argument("--task-id", type=int, choices=tuple(task_instructions), required=True)
    argument_parser.add_argument("--task-language", default=None)
    argument_parser.add_argument("--seed", type=int, default=0)
    argument_parser.add_argument("--max-episode-steps", type=int, default=runtime_config.EPISODE_STEPS)
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=8110)
    argument_parser.add_argument("--transport", choices=("http", "socket"), default="http")
    argument_parser.add_argument("--parent-watch", action="store_true")
    command_line_options = argument_parser.parse_args()
    from environments.real_world.yam.robot_connection_and_control.arm_control_environment import YamAgentEnv

    try:
        config = runtime_config.load_config(
            command_line_options.robot_config,
            task_id=command_line_options.task_id,
            task_language=command_line_options.task_language,
            seed=command_line_options.seed,
            max_episode_steps=command_line_options.max_episode_steps,
        )
        runtime_config.validate_site_poses(config)
    except ValueError as error:
        argument_parser.error(str(error))
    environment = YamAgentEnv(config)
    metadata = env_runtime_contract(
        task_id=command_line_options.task_id,
        seed=command_line_options.seed,
        max_episode_steps=command_line_options.max_episode_steps,
        joint_servo=config.get("joint_servo"),
    )
    metadata["execution"]["joint_limit_min"] = environment.lower.tolist()
    metadata["execution"]["compact_control"] = True
    metadata["execution"]["joint_limit_max"] = environment.upper.tolist()
    facade = YamEnvFacade(environment, metadata=metadata)
    try:
        facade.serve(
            host=command_line_options.host,
            port=command_line_options.port,
            transport=command_line_options.transport,
            parent_watch=command_line_options.parent_watch,
        )
    except KeyboardInterrupt:
        pass
    finally:
        while True:
            try:
                facade.close()
                break
            except Exception:
                logging.exception("YAM shutdown incomplete; keeping runtime alive")
                try:
                    input("home 回位未完成；检查路径后按回车重试。请勿直接关闭终端：")
                except EOFError:
                    logging.error("No input; support the arms before manually stopping this process.")
                    threading.Event().wait()


if __name__ == "__main__":
    main()
