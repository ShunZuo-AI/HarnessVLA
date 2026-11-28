# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robocasa 接入，创建并持有机器人/仿真环境，将环境操作暴露为 RPC 服务。"""

import argparse
import inspect
import os
import re
import sys
import numpy as np
from harnessvla.robots.components.action_spec import box_action_spec
from harnessvla.robots.components.env_facade_base import BaseEnvFacade
from harnessvla.utils.rpc.main_thread_serve import MainThreadServeMixin
from harnessvla.utils.run_logging import get_logger

logger = get_logger("robocasa_env_server")


default_cams = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]


def split_kwargs(split):
    """复用 RoboCasa 按划分选择场景布局的规则。"""
    if split == "target":
        return {"obj_instance_split": "target", "layout_ids": None, "style_ids": None, "layout_and_style_ids": list(zip(range(1, 11), range(1, 11)))}
    if split == "pretrain":
        return {"obj_instance_split": "pretrain", "layout_ids": -2, "style_ids": -2, "layout_and_style_ids": None}
    if split == "all":
        return {"obj_instance_split": None, "layout_ids": -3, "style_ids": -3, "layout_and_style_ids": None}
    if split is None:
        return {"obj_instance_split": None, "layout_ids": None, "style_ids": None, "layout_and_style_ids": None}
    raise ValueError('split must be {None,"all","pretrain","target"}')


class RoboCasaEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """在单线程中通过 RPC 访问原生 robosuite 环境。"""

    def __init__(self, task_name, split="target", seed=0, camera_h=256, camera_w=256, cameras=None, use_camera_obs=False):
        super().__init__()
        import robocasa  # noqa: F401 — registers robocasa envs
        import robosuite
        from robosuite.controllers import load_composite_controller_config

        self.task_name = task_name
        self.split = split
        self.seed = seed
        self.cameras = list(cameras) if cameras else list(default_cams)
        self.camera_h, self.camera_w = camera_h, camera_w

        controller_config = load_composite_controller_config(controller=None, robot="PandaOmron")
        environment_options = dict(
            env_name=task_name,
            robots="PandaOmron",
            controller_configs=controller_config,
            camera_names=self.cameras,
            camera_widths=camera_w,
            camera_heights=camera_h,
            has_renderer=False,
            has_offscreen_renderer=True,
            ignore_done=True,
            use_object_obs=True,
            use_camera_obs=use_camera_obs,  # off -> no per-step render (EGL-safe OSC loops)
            camera_depths=False,  # depth rendered on demand
            seed=seed,
            **split_kwargs(split),
        )
        self.env = robosuite.make(**environment_options)
        self._meta = {"task_name": self.task_name, "split": self.split, "seed": self.seed, "camera_h": self.camera_h, "camera_w": self.camera_w}

    def register_rpc_methods(self):
        """注册全部 RPC 方法。"""
        super().register_rpc_methods()
        self._rpc["env.check_success"] = self.check_success
        self._rpc["env.get_camera_transform"] = self.get_camera_transform
        self._rpc["env.grasp_contact"] = self.grasp_contact
        self._rpc["env.reassemble_env_action"] = self.reassemble_env_action
        self._rpc["env.get_success_criteria_text"] = self.get_success_criteria_text
        self._rpc["env.get_task_progress"] = self.get_task_progress
        # Read-only methods
        self._readonly_methods.update([
            "env.check_success",
            "env.get_camera_transform",
            "env.grasp_contact",
            "env.get_success_criteria_text",
            "env.get_task_progress",
        ])

    def get_action_spec(self) -> dict:
        """返回 PandaOmron 组合动作布局和原生边界。"""
        low, high = self.env.action_spec
        controller = self.env.robots[0].composite_controller
        parts = controller.part_controllers
        arm = parts["right"]
        torso = parts["torso"]
        descriptions = {
            "right": (
                f"OSC_POSE [x, y, z, rx, ry, rz], {arm.input_type} control in the "
                f"{arm.input_ref_frame} reference frame; rotation is axis-angle, "
                "not Euler angles. "
                f"Input range {arm.input_min.tolist()} to {arm.input_max.tolist()} "
                f"maps to {arm.output_min.tolist()} to {arm.output_max.tolist()} "
                "(xyz metres, rotation radians) for delta control; absolute "
                "control takes xyz metres and axis-angle radians directly"
            ),
            "right_gripper": "gripper: -1 opens, +1 closes, 0 keeps the current command",
            "base": (
                "base [vx, vy, yaw_rate]: x/y linear velocity in metres/second in the current base frame, positive yaw counterclockwise in radians/second"
            ),
            "torso": (
                f"vertical torso joint, {torso.input_type} position control; "
                f"input range {torso.input_min.tolist()} to {torso.input_max.tolist()} "
                f"maps to {torso.output_min.tolist()} to {torso.output_max.tolist()} "
                "metres for delta control; positive raises the torso"
            ),
        }
        layout = [f"values[{start}:{end}]: {descriptions[name]}." for name, (start, end) in controller._action_split_indexes.items()]
        layout.append(
            f"values[{len(low) - 1}]: base_mode; >0 updates arm deltas from the "
            "previous desired pose (track the moving base), <=0 from the current "
            "achieved pose. This selects the arm goal update rule, not whether "
            "base velocity commands execute."
        )
        return {"default": box_action_spec(low, high, "Native PandaOmron HYBRID_MOBILE_BASE action. " + " ".join(layout))}

    def get_env_meta(self):
        return self._meta

    def reset(self):
        # 重置前同步随机数种子，以复现评测场景；episode_seed = (run_seed + env_idx) * 100000 + episode_id。
        rs_env = os.environ.get("RLDX_RESET_SEED")
        if rs_env:
            import random

            sd = int(rs_env)
            random.seed(sd)
            np.random.seed(sd)
            if hasattr(self.env, "seed"):
                self.env.seed = sd
            if hasattr(self.env, "rng"):
                self.env.rng = np.random.default_rng(sd)
        return self.env.reset()

    def step(self, flat_action):
        """执行 PandaOmron 原生 12 维组合控制动作。"""
        a = np.asarray(flat_action, dtype=np.float64).reshape(-1)
        assert a.shape[0] == self.env.action_dim, f"action dim {a.shape[0]} != env.action_dim {self.env.action_dim}"
        observation, reward, done, info = self.env.step(a)
        return observation, reward, done, info

    def check_success(self):
        return bool(self.env._check_success())

    def render_camera(self, camera_name, height, width, depth):
        """按 robosuite 原生方向渲染图像和米制深度。"""
        import robosuite.utils.camera_utils as CU

        out = self.env.sim.render(width=width, height=height, camera_name=camera_name, depth=depth)
        if depth:
            rgb, d = out
            # 清理并裁剪归一化深度到 [0,1]，避免无效值导致渲染服务退出。
            d = np.nan_to_num(d, nan=1.0, posinf=1.0, neginf=0.0)
            d = np.clip(d, 0.0, 1.0)
            if d.ndim == 3:
                depth = CU.get_real_depth_map(self.env.sim, d)[..., 0]
            else:
                depth = CU.get_real_depth_map(self.env.sim, d[..., None])[..., 0]
            return rgb, depth
        return out

    def get_camera_meta(self, camera_name, height=None, width=None):
        import robosuite.utils.camera_utils as CU

        intrinsic_matrix = CU.get_camera_intrinsic_matrix(self.env.sim, camera_name, height, width)
        camera_to_world = CU.get_camera_extrinsic_matrix(self.env.sim, camera_name)  # cam->world
        m = self.env.sim.model
        extent = m.stat.extent
        return {
            "camera_name": camera_name,
            "height": height,
            "width": width,
            "intrinsic": np.asarray(intrinsic_matrix, dtype=np.float64).tolist(),
            "extrinsic_cam2world": np.asarray(camera_to_world, dtype=np.float64).tolist(),
            "depth_near": float(m.vis.map.znear * extent),
            "depth_far": float(m.vis.map.zfar * extent),
        }

    def get_camera_transform(self, camera_name, height=None, width=None):
        import robosuite.utils.camera_utils as CU

        world_to_pixel = CU.get_camera_transform_matrix(self.env.sim, camera_name, height, width)
        return np.linalg.inv(world_to_pixel)  # T_p2w

    def get_task_language(self) -> str | None:
        return self.env.get_ep_meta().get("lang")

    def grasp_contact(self):
        """检查夹爪当前是否接触任务物体。"""
        try:
            robo = self.env  # robosuite Kitchen env
            grip = robo.robots[0].gripper  # {"right": GripperModel}
            for name, obj in robo.objects.items():
                try:
                    if robo._check_grasp(grip, obj):
                        return True, name
                except Exception:
                    continue
        except Exception:
            pass
        return False, None

    def reassemble_env_action(self, unmap_result):
        """根据环境机器人布局将拆分动作还原为扁平向量。"""
        from robosuite.controllers.composite.composite_controller import HybridMobileBase

        env_action = []
        for robot in self.env.robots:
            cc = robot.composite_controller
            pf = robot.robot_model.naming_prefix
            a = np.zeros(cc.action_limits[0].shape)
            for part_name in cc.part_controllers:
                s, e = cc._action_split_indexes[part_name]
                a[s:e] = unmap_result.pop(f"{pf}{part_name}")
            if isinstance(cc, HybridMobileBase):
                a[-1] = unmap_result.pop(f"{pf}base_mode")
            env_action.append(a)
        return np.concatenate(env_action)

    def get_success_criteria_text(self):
        """返回当前任务的成功条件文本。"""
        environment = self.env
        out = []
        try:
            source = inspect.getsource(type(environment)._check_success)
            out.append(
                "# SUCCESS CONDITION for this task (env._check_success)\n"
                "# You must make this return True. Object positions are NOT given —\n"
                "# localize every named object/fixture from the camera+world maps.\n\n" + source
            )
            try:
                import robocasa.utils.object_utils as OU

                for fn in sorted(set(re.findall(r"OU\.(\w+)\(", source))):
                    f = getattr(OU, fn, None)
                    if f is None:
                        continue
                    try:
                        out.append("## helper OU.%s\n%s" % (fn, inspect.getsource(f)))
                    except Exception:
                        pass
            except Exception:
                pass
            for fix, meth in sorted(set(re.findall(r"self\.(\w+)\.(\w+)\(", source))):
                obj = getattr(environment, fix, None)
                if not (obj is not None and hasattr(type(obj), meth)):
                    continue
                try:
                    out.append("## %s.%s\n%s" % (fix, meth, inspect.getsource(getattr(type(obj), meth))))
                except Exception:
                    pass
        except Exception as exception:
            out.append("(_check_success extraction failed: %s)" % exception)
        return "\n\n".join(out)[:9000]

    def get_task_progress(self):
        """返回当前任务的进度数据。"""
        environment = self.env
        prog = {}
        code = type(environment)._check_success.__code__
        try:
            source = inspect.getsource(type(environment)._check_success)
            # 解析成功条件中的完整属性路径，读取最终标量或布尔值。
            for path in sorted(set(re.findall(r"self\.([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)", source))):
                obj = environment
                ok = True
                for part in path.split("."):
                    obj = getattr(obj, part, None)
                    if obj is None:
                        ok = False
                        break
                if not ok:
                    continue
                key = path.replace(".", "_")
                if isinstance(obj, (bool, np.bool_)):
                    prog[key] = bool(obj)
                elif isinstance(obj, (int, np.integer)):
                    prog[key] = int(obj)
                elif isinstance(obj, (float, np.floating)):
                    prog[key] = round(float(obj), 4)
        except Exception:
            pass
        # trace ONE read-only call of _check_success; grab its return-frame locals
        captured = {}

        def _tracer(frame, event, arg):
            if event == "call" and frame.f_code is code:

                def _local(f, e, a):
                    if e == "return":
                        captured.update(f.f_locals)
                    return _local

                return _local
            return None

        old = sys.gettrace()
        try:
            sys.settrace(_tracer)
            environment._check_success()
        except Exception:
            pass
        finally:
            sys.settrace(old)
        for k, v in captured.items():
            if k == "self" or k in prog:
                continue
            if isinstance(v, (bool, np.bool_)):
                prog[k] = bool(v)
            elif isinstance(v, (int, np.integer)):
                prog[k] = int(v)
            elif isinstance(v, (float, np.floating)):
                prog[k] = round(float(v), 4)
        return prog

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", type=str, default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    argument_parser.add_argument(
        "--cuda-device", type=int, default=None, help="GPU device to pin MuJoCo EGL rendering and the torch default device to (physical CUDA ordinal)."
    )
    argument_parser.add_argument("--task-name", default="OpenDrawer")
    argument_parser.add_argument("--split", default="target")
    argument_parser.add_argument("--seed", type=int, default=0)
    command_line_options = argument_parser.parse_args()

    if command_line_options.cuda_device is not None:
        # 不覆盖 CUDA_VISIBLE_DEVICES，避免 robosuite 混淆 EGL 与 CUDA 序号；分别设置渲染与计算设备。
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None:
            logger.warning(
                "CUDA_VISIBLE_DEVICES=%s is set; clearing it and pinning via "
                "MUJOCO_EGL_DEVICE_ID + torch.cuda.set_device(--cuda-device=%s) "
                "instead (robosuite's CVD assertion is incompatible with EGL<->CUDA mapping)",
                prev,
                command_line_options.cuda_device,
            )
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        from harnessvla.utils.select_render_device import configure_egl_device

        configure_egl_device(command_line_options.cuda_device)
        import torch

        torch.cuda.set_device(command_line_options.cuda_device)

    facade = RoboCasaEnvFacade(command_line_options.task_name, split=command_line_options.split, seed=command_line_options.seed)
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
