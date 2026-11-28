# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""实现基于 RLDX-1 的闭环抓取和接触操作技能。"""

import os
from collections import deque
from contextlib import nullcontext
import imageio.v2 as imageio
import numpy as np
from environments.simulation.robocasa.robot_connection_and_control.robot_command_client import RoboCasaEnvClient
from harnessvla.session.env_capture import CapturingEnvClient
from harnessvla.utils.run_logging import get_logger

logger = get_logger("rldx_skill")


class RLDXSkill:
    def __init__(self, env_client: RoboCasaEnvClient | CapturingEnvClient, vla_client=None, check_cancelled=None):
        self.env = env_client  # RoboCasaEnvClient
        self._vla_client = vla_client  # VLA RPC client (when set, _load() uses it instead of loading the model directly)
        self._check_cancelled = check_cancelled  # optional cancellation checkpoint callback
        self._vdi = None  # video delta indices, e.g. [-6,-4,-2,0]
        self._hist = None  # deque of raw frame dicts
        self._unmap = None  # lazy: eval's PandaOmronKeyConverter.unmap_action
        self._last_prompt = None
        # 设置 RLDX_VIDEO_DIR 后复用已有三路相机帧，每次运行保存一段视频。
        self._video_dir = os.environ.get("RLDX_VIDEO_DIR") or None
        self._video_fps = int(os.environ.get("RLDX_VIDEO_FPS", "20"))
        self._video_idx = 0  # cmd counter for cmd_NN.mp4 naming
        self._frames = None  # list of HxWx3 uint8 for the current run() call

    def _load(self):
        if self._vdi is not None:
            return
        mod = self._vla_client.get_modality_config()
        self._vdi = np.asarray(mod["video_delta_indices"])
        self._hist = deque(maxlen=mod["hist_maxlen"])
        print(f"[rldx_skill] modality loaded via RPC; video_delta_indices={self._vdi.tolist()} hist_maxlen={self._hist.maxlen}", flush=True)

    # 三路 VLA 相机使用 256 分辨率，与评测观测一致。
    VLA_OBS_RES = 256

    def _raw_frame(self, task_text):
        e = self.env
        o = e.current_raw_obs
        # render the 3 VLA cameras at the eval's resolution (256)
        r = self.VLA_OBS_RES
        left_camera_image = e.render_camera("robot0_agentview_left", height=r, width=r)
        right_camera_image = e.render_camera("robot0_agentview_right", height=r, width=r)
        wrist_camera_image = e.render_camera("robot0_eye_in_hand", height=r, width=r)
        return {
            "state.gripper_qpos": np.asarray(o["robot0_gripper_qpos"], np.float32),
            "state.base_position": np.asarray(o["robot0_base_pos"], np.float32),
            "state.base_rotation": np.asarray(o["robot0_base_quat"], np.float32),
            "state.end_effector_position_relative": np.asarray(o["robot0_base_to_eef_pos"], np.float32),
            "state.end_effector_rotation_relative": np.asarray(o["robot0_base_to_eef_quat"], np.float32),
            "video.robot0_agentview_left": left_camera_image.astype(np.uint8),
            "video.robot0_agentview_right": right_camera_image.astype(np.uint8),
            "video.robot0_eye_in_hand": wrist_camera_image.astype(np.uint8),
            "annotation.human.task_description": task_text,
        }

    def _seed_hist(self, task_text):
        """复制当前帧填充策略历史，与评测重置行为一致。"""
        frame = self._raw_frame(task_text)
        self._hist.clear()
        for _ in range(self._hist.maxlen):
            self._hist.append(frame)

    def _record_frame(self, task_text):
        """环境执行一步后向历史追加一帧。"""
        self._hist.append(self._raw_frame(task_text))

    def _capture_video_frame(self):
        """复用历史中三路 VLA 图像并横向拼接录像帧。"""
        if self._frames is None or not self._hist:
            return
        f = self._hist[-1]
        try:
            tiles = [f["video.robot0_agentview_left"], f["video.robot0_agentview_right"], f["video.robot0_eye_in_hand"]]
            self._frames.append(np.concatenate(tiles, axis=1))  # (H, 3W, 3) uint8
        except Exception:
            pass

    def _flush_video(self):
        """将本次运行采集的图像写入命令视频。"""
        if self._video_dir is None or not self._frames:
            self._frames = None
            return None
        os.makedirs(self._video_dir, exist_ok=True)
        path = os.path.join(self._video_dir, f"cmd_{self._video_idx:02d}.mp4")
        try:
            imageio.mimwrite(path, self._frames, fps=self._video_fps, codec="libx264", macro_block_size=1)
            print(f"[rldx_skill] wrote video ({len(self._frames)} frames) -> {path}", flush=True)
        except Exception as e:
            print(f"[rldx_skill] video write failed: {e}", flush=True)
            path = None
        self._frames = None
        return path

    def _build_obs(self, task_text):
        """按评测历史索引构造单环境批量观测。"""
        buffer = list(self._hist)
        index = [len(buffer) + (int(d) - 1) for d in self._vdi]  # vdi-1 offset from end
        index = [max(0, min(len(buffer) - 1, k)) for k in index]
        cur = buffer[-1]  # state/annotation = current
        observation = {}
        for k, value in cur.items():
            if k.startswith("video."):
                stack = np.stack([buffer[j][k] for j in index], axis=0)  # (T,H,W,3)
                observation[k] = stack[None]  # (1,T,H,W,3)
            elif k.startswith("state."):
                observation[k] = np.asarray(value)[None][None]  # (1,1,D)
            else:
                observation[k] = [task_text]  # (1,) annotation
        return observation

    def _build_env_action(self, eef_pos, eef_rot, gripper_close, base_motion, control_mode):
        """按原生评测控制器布局组装 robosuite 动作。"""
        if self._unmap is None:
            from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter

            self._unmap = PandaOmronKeyConverter.unmap_action
        ad = self._unmap({
            "action.end_effector_position": np.asarray(eef_pos, np.float64).reshape(-1),
            "action.end_effector_rotation": np.asarray(eef_rot, np.float64).reshape(-1),
            "action.gripper_close": np.asarray(gripper_close, np.float64).reshape(-1),
            "action.base_motion": np.asarray(base_motion, np.float64).reshape(-1),
            "action.control_mode": np.asarray(control_mode, np.float64).reshape(-1),
        })
        return self.env.reassemble_env_action(ad)

    def _grasp_contact(self):
        """检查双指垫是否同时接触同一任务物体。"""
        return self.env.grasp_contact()

    def run(
        self,
        prompt,
        max_chunks=15,
        n_action_steps=8,
        base_clip=None,
        settle_eps=0.012,
        settle_patience=2,
        force_reset=False,
        recording=False,
        record_frame=None,
    ):
        """闭环执行 RLDX，直到满足停止条件并报告原因。"""
        self._load()
        # Start a fresh video buffer for this run() call (no-op if RLDX_VIDEO_DIR unset).
        self._frames = [] if self._video_dir is not None else None
        # 指令变化或 force_reset 时清空策略记忆、RTC 与帧历史；同指令重试保留连续状态。
        new_task = force_reset or prompt != self._last_prompt
        self._last_prompt = prompt
        # 首次调用或指令变化时用当前帧初始化历史。
        if new_task or not self._hist:
            self._seed_hist(prompt)
        fresh = new_task
        base0 = np.asarray(self.env.current_raw_obs["robot0_base_pos"], np.float64)[:2].copy()
        eef_prev = np.asarray(self.env.eef_pos, np.float64).copy()
        grip_prev = float(self.env.gripper_qpos[0])
        eef_min_z = float(self.env.eef_pos[2])
        peak_lift = 0.0
        applied = 0
        settled = 0
        status = "cap"
        grasp_ever = False
        grasp_obj = None
        last_cmd_close = False
        for c in range(max_chunks):
            observation = self._build_obs(prompt)
            options = {"reset_memory": [fresh]}
            fresh = False
            if self._check_cancelled is not None:
                self._check_cancelled()
            prediction = self.env.prediction(prompt) if isinstance(self.env, CapturingEnvClient) else nullcontext()
            with prediction:
                actions = self._vla_client.predict(observation, options)
                # gym Dict -> native flat 12-d [eef_pos(3),eef_rot(3),gripper(1),base(4),mode(1)]
                horizon = actions["action.gripper_close"].shape[1]
                for step in range(min(n_action_steps, horizon)):
                    base_motion = np.asarray(actions["action.base_motion"])[0, step]
                    if base_clip is not None:
                        # rldx_arm only: clamp base velocities so the VLA micro-aligns but
                        # can't drive off (eval/rldx_skill pass base_clip=None = full motion).
                        base_motion = np.clip(base_motion, -base_clip, base_clip)
                    # Build the action through the EVAL's own conversion (binarizes gripper +
                    # control_mode); identical to how the policy is evaluated. See _build_env_action.
                    last_cmd_close = float(np.asarray(actions["action.gripper_close"])[0, step].reshape(-1)[0]) >= 0.5
                    a = self._build_env_action(
                        np.asarray(actions["action.end_effector_position"])[0, step],
                        np.asarray(actions["action.end_effector_rotation"])[0, step],
                        np.asarray(actions["action.gripper_close"])[0, step],
                        base_motion,
                        np.asarray(actions["action.control_mode"])[0, step],
                    )
                    if self._check_cancelled is not None:
                        self._check_cancelled()
                    self.env.step(a)
                    if recording:
                        record_frame()
                    applied += 1
                    self._record_frame(prompt)  # PER-SIM-STEP history (matches eval cadence)
                    self._capture_video_frame()  # OPTIONAL video (no-op if RLDX_VIDEO_DIR unset)
            # ROBUST grasp check once per chunk (direction-agnostic; see _grasp_contact)
            g_now, g_obj = self._grasp_contact()
            if g_now:
                grasp_ever = True
                grasp_obj = grasp_obj or g_obj
            if self.env.check_success():
                status = "success"
                break
            eef_now = np.asarray(self.env.eef_pos, np.float64)
            grip_now = float(self.env.gripper_qpos[0])
            eef_min_z = min(eef_min_z, float(eef_now[2]))
            peak_lift = max(peak_lift, float(eef_now[2] - eef_min_z))
            if float(np.linalg.norm(eef_now - eef_prev)) < settle_eps and abs(grip_now - grip_prev) < 0.003:
                settled += 1
                if settled >= settle_patience:
                    status = "settled"
                    break  # VLA idle = finished its action
            else:
                settled = 0
            eef_prev = eef_now.copy()
            grip_prev = grip_now
        grip = float(self.env.gripper_qpos[0])
        base1 = np.asarray(self.env.current_raw_obs["robot0_base_pos"], np.float64)[:2]
        # 同时报告指垫接触与夹爪受阻信号，不依赖单一抬升指标判定抓取。
        grasp_now, gobj_now = self._grasp_contact()
        grasp_obj = gobj_now or grasp_obj
        held_apart = bool(last_cmd_close and 0.004 < grip < 0.039)  # closed onto something
        grasped_now = bool(grasp_now or held_apart)  # holding at END of call
        grasp_detected = bool(grasp_ever or grasped_now)  # held at SOME point
        video_path = self._flush_video()  # write cmd_NN.mp4 (no-op if disabled)
        self._video_idx += 1
        result = {
            "ok": True,
            "prompt": prompt,
            "status": status,
            "chunks": c + 1,
            "steps_applied": applied,
            "grasped": grasped_now,  # holding at end-of-call (carry-ready)
            "grasp_detected": grasp_detected,  # grabbed at some chunk (may have placed since)
            "grasp_contact": bool(grasp_now),  # fingerpad↔object contact (gold standard)
            "held_apart": held_apart,  # commanded-close + fingers wedged apart
            "grasp_obj": grasp_obj,  # which task object, if contact-identified
            "gripper_qpos": round(grip, 3),
            "peak_lift": round(peak_lift, 3),
            "base_clip": base_clip,
            "base_drift": round(float(np.linalg.norm(base1 - base0)), 3),
        }
        if video_path:
            result["video"] = video_path
        return result

    def reset_session(self):
        if self._vla_client is not None:
            try:
                self._vla_client.reset_session()
            except Exception:
                logger.warning("VLA reset_session RPC failed; RLDX memory/RTC state may not be reset for the next task", exc_info=True)
        self._last_prompt = None  # post-reset: next call is a fresh task
        if self._hist is not None:
            self._hist.clear()
