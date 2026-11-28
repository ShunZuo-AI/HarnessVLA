# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robocasa 接入，基于环境接口实现动作、夹爪和策略调用等执行原语。"""

import os
from typing import Annotated
import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation as R
from environments.simulation.robocasa.planner_tools.rldx_skill import RLDXSkill
from harnessvla.tools import ToolResult, tool

osc_pos_scale = 0.05  # action 1.0 -> 0.05 m target delta
osc_rot_scale = 0.5  # action 1.0 -> 0.5 rad


class RoboCasaPrimitives:
    def __init__(self, env_client, workdir, hi_res, vla_client, check_cancelled=None, allow_reset: bool | None = None):
        self.env = env_client
        self.workdir = workdir
        self.hi_res = hi_res
        # 长动作循环前检查取消信号，及时停止被中断的工具。
        self._check_cancelled = check_cancelled
        # 每步保存定位用世界坐标图，仅保留最近 _keep_heavy 步的大型文件。
        self._keep_heavy = int(os.environ.get("RLDX_KEEP_HEAVY_NPY", "25"))
        # 仅探索模式允许通过 RLDX_ALLOW_RESET 重置；匹配场景评测禁止重试回合。
        self._allow_reset = bool(int(os.environ.get("RLDX_ALLOW_RESET", "0"))) if allow_reset is None else bool(allow_reset)
        os.makedirs(workdir, exist_ok=True)
        self.env.reset()
        self._pos_jac = None  # 3x3 action(arm xyz) -> world dpos
        self._fwd_offset = None  # world_forward_heading = base_yaw + offset
        self._cam_meta_cache = {}
        self._rldx = RLDXSkill(self.env, vla_client=vla_client, check_cancelled=check_cancelled)
        # 手动动作或重置后标记 VLA 历史失效，下次预测重新初始化；连续 VLA 调用保留历史。
        self._vla_desync = True
        # Recording (off by default — zero overhead when not recording)
        self._recording = False
        self._frames = []

    def start_recording(self):
        self._recording = True
        self._frames = []

    def record_frame(self, img=None):
        """录像启用时将当前主视角加入缓冲区。"""
        if img is None:
            img = self.env.render_camera(camera_name="agentview", height=256, width=256, depth=False)
            img = np.asarray(img, dtype=np.uint8)
            img = np.ascontiguousarray(img)
        self._frames.append(img)

    def recorded_frame_count(self) -> int:
        return len(self._frames)

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self._frames[int(start) :])

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._recording = False
        self._frames = []
        return frames

    def execute_action(self, values: list[float]) -> ToolResult:
        """执行原生动作并使 VLA 历史失效。"""
        action = self.env.validate_action(values)
        if self._check_cancelled is not None:
            self._check_cancelled()
        self._vla_desync = True
        self.env.step(action)
        if self._recording:
            self.record_frame()
        return ToolResult(data={"executed_steps": 1})

    def _zero(self, base_mode=-1.0):
        a = np.zeros(12)
        a[11] = base_mode
        return a

    def _hold_gripper_val(self, g):
        # +1 close/hold, -1 open
        return float(np.clip(g, -1, 1))

    def _resolve_grip(self, gripper, target_q):
        """计算夹爪命令，hold 模式维持动作开始时的开度。"""
        if isinstance(gripper, str) or gripper is None:
            cur = float(self.env.gripper_qpos[0])
            return float(np.clip(60.0 * (cur - target_q), -1.0, 1.0))  # +a[6] closes (qpos↓)
        return self._hold_gripper_val(gripper)

    def _step_arm(self, dpos=(0, 0, 0), drot=(0, 0, 0), gripper=-1.0, n=1):
        a = self._zero(base_mode=-1.0)
        a[0:3] = np.clip(np.asarray(dpos) / osc_pos_scale, -1, 1)
        a[3:6] = np.clip(np.asarray(drot) / osc_rot_scale, -1, 1)
        a[6] = self._hold_gripper_val(gripper)
        for _ in range(n):
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        return self.env.eef_pos

    def _calibrate_pos_jacobian(self, gripper=-1.0):
        """用三个单位动作估计控制位移到世界位移的雅可比。"""
        columns = []
        for axis in range(3):
            p0 = self.env.eef_pos.copy()
            a = self._zero()
            a[axis] = 0.4
            a[6] = gripper
            for _ in range(3):
                if self._check_cancelled is not None:
                    self._check_cancelled()
                self.env.step(a)
                if self._recording:
                    self.record_frame()
            d = (self.env.eef_pos - p0) / (0.4 * 3)  # world dpos per unit action
            columns.append(d)
            # settle back is not needed (closed-loop re-reads); keep going
        self._pos_jac = np.stack(columns, axis=1)  # 3x3: world_dpos = J @ a_xyz
        return self._pos_jac

    @tool
    def move_to(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        gripper: float | str = "hold",
        step_clip: float = 0.02,
        max_steps: int = 200,
        tol: float = 0.012,
    ) -> ToolResult:
        """Servo to world XYZ while holding pitch/yaw. Gripper: +1 close, -1 open, hold keeps finger width.
        Keep each displacement within 0.30 m; split longer moves into raised waypoints.

        Args:
            xyz: World-frame target [x, y, z] in meters
            gripper: Gripper: +1 close, -1 open, or 'hold' to maintain current finger width (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget (default 200)
            tol: Position tolerance, m (default 0.012)
        """
        self._vla_desync = True
        target = np.asarray(xyz, dtype=np.float64)
        target_q = float(self.env.gripper_qpos[0])  # finger width to hold
        if self._pos_jac is None:
            self._calibrate_pos_jacobian(gripper=self._resolve_grip(gripper, target_q))
        position_jacobian_pseudoinverse = np.linalg.pinv(self._pos_jac)
        for index in range(max_steps):
            cur = self.env.eef_pos
            error = target - cur
            distance = float(np.linalg.norm(error))
            if distance < tol:
                return ToolResult(
                    data={"ok": True, "steps": index, "final_dist": distance, "eef": cur.tolist(), "gripper_qpos": round(float(self.env.gripper_qpos[0]), 4)}
                )
            step_world = error if distance <= step_clip else error / distance * step_clip
            a_xyz = np.clip(position_jacobian_pseudoinverse @ step_world, -1, 1)
            a = self._zero()
            a[0:3] = a_xyz
            a[6] = self._resolve_grip(gripper, target_q)
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        cur = self.env.eef_pos
        return ToolResult(
            data={
                "ok": False,
                "steps": max_steps,
                "final_dist": float(np.linalg.norm(target - cur)),
                "eef": cur.tolist(),
                "gripper_qpos": round(float(self.env.gripper_qpos[0]), 4),
            }
        )

    @tool
    def move_delta(
        self, dxyz: Annotated[list[float], Field(min_length=3, max_length=3)], gripper: float | str = "hold", step_clip: float = 0.02, max_steps: int = 80
    ) -> ToolResult:
        """Move by world-frame dxyz from the current EEF position; hold preserves finger width.

        Args:
            dxyz: Relative displacement [dx, dy, dz] in meters
            gripper: Gripper: +1 close, -1 open, or 'hold' (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget (default 80)
        """
        self._vla_desync = True
        return self.move_to(self.env.eef_pos + np.asarray(dxyz), gripper, step_clip, max_steps)

    @tool
    def rotate_pitch(self, target_pitch: float = 0.6, gripper: float = 1, n: int = 12) -> ToolResult:
        """Tilt the wrist forward (axis-angle about the control X-axis). This pitches the gripper down/up. Holds xyz fixed. Use before threading the gripper into a narrow opening whose front face normal is along world +/-y.

        Args:
            target_pitch: Absolute pitch target, radians (clamped +/-1.5; default 0.6)
            gripper: Gripper command held during rotation (default +1)
            n: Number of env steps for the rotation (default 12)
        """
        self._vla_desync = True
        per = float(np.clip(target_pitch, -1.5, 1.5)) / n
        for _ in range(n):
            self._step_arm(drot=(per, 0, 0), gripper=gripper, n=1)
        return ToolResult(data={"ok": True, "eef": self.env.eef_pos.tolist()})

    @tool
    def set_gripper(self, gripper: float = 1, steps: int = 10) -> ToolResult:
        """Hold the current EEF pose and drive the gripper command for `steps` env steps. Use to firm up a grip mid-carry or to actively open/close the gripper.

        Args:
            gripper: Gripper command: +1 close, -1 open (default +1)
            steps: Number of env steps to hold (default 10)
        """
        self._vla_desync = True
        g = self._hold_gripper_val(gripper)
        a = self._zero()
        a[6] = g
        for _ in range(steps):
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        return ToolResult(data={"ok": True, "gripper_qpos": self.env.gripper_qpos.tolist()})

    @tool
    def release(self, steps: int = 10) -> ToolResult:
        """Open the gripper for `steps` env steps while holding EEF in place. Delegates to set_gripper(-1.0, steps=steps). Use to drop a grasped object.

        Args:
            steps: Number of env steps (default 10)
        """
        return self.set_gripper(-1.0, steps=steps)

    @tool
    def scripted_grasp(
        self, xyz: Annotated[list[float], Field(min_length=3, max_length=3)], approach_z: float = 0.1, grasp_z_offset: float = 0.0, step_clip: float = 0.02
    ) -> ToolResult:
        """Open, approach, descend, close and lift at world XYZ.
        approach_z and grasp_z_offset are relative to XYZ; prefer rldx_arm for difficult grasps.

        Args:
            xyz: World-frame grasp target [x, y, z] in meters
            approach_z: Z offset above target before descent, m (default 0.10)
            grasp_z_offset: Z offset at grasp point (default 0.0; negative = below target)
            step_clip: Per-step dxyz cap during descent, m (default 0.02)
        """
        t = np.asarray(xyz, dtype=np.float64)
        self.set_gripper(-1.0, steps=4)
        r = self.move_to(t + [0, 0, approach_z], gripper=-1.0, step_clip=step_clip)
        if not r.data["ok"]:
            return ToolResult(data={**r.data, "stage": "approach"})
        r = self.move_to(t + [0, 0, grasp_z_offset], gripper=-1.0, step_clip=0.012, tol=0.01)
        if not r.data["ok"]:
            return ToolResult(data={**r.data, "stage": "descent"})
        self.set_gripper(+1.0, steps=14)
        r = self.move_to(t + [0, 0, approach_z + 0.05], gripper="hold", step_clip=0.015)
        if not r.data["ok"]:
            return ToolResult(data={**r.data, "stage": "lift"})
        return ToolResult(data={"ok": True, "gripper_qpos": self.env.gripper_qpos.tolist(), "eef": self.env.eef_pos.tolist()})

    def _base_pose(self):
        o = self.env.current_raw_obs
        return (np.asarray(o["robot0_base_pos"], dtype=np.float64), np.asarray(o["robot0_base_quat"], dtype=np.float64))

    @tool
    def move_base(self, forward: float = 0, lateral: float = 0, turn: float = 0, steps: int = 10, gripper: float | str = "hold") -> ToolResult:
        """Drive in the local frame: forward, lateral right, turn counterclockwise; values clamp to [-1,1].
        Use navigate_to for long distances; hold preserves finger width.

        Args:
            forward: Forward velocity, [-1, 1] (default 0)
            lateral: Lateral / strafe velocity, [-1, 1] (default 0)
            turn: Yaw rotation velocity, [-1, 1] (default 0)
            steps: Number of env steps (default 10)
            gripper: Gripper while driving: +1 close, -1 open, or 'hold' (default 'hold')
        """
        self._vla_desync = True
        target_q = float(self.env.gripper_qpos[0])
        a = self._zero(base_mode=1.0)
        a[7:10] = [np.clip(forward, -1, 1), np.clip(lateral, -1, 1), np.clip(turn, -1, 1)]
        bp0, _ = self._base_pose()
        for _ in range(steps):
            a[6] = self._resolve_grip(gripper, target_q)
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        bp1, _ = self._base_pose()
        return ToolResult(data={"ok": True, "base_moved": (bp1 - bp0).tolist(), "base_pos": bp1.tolist()})

    def _yaw(self):

        return float(R.from_quat(np.asarray(self.env.current_raw_obs["robot0_base_quat"])).as_euler("xyz")[2])

    def _calibrate_forward(self, gripper=1.0):
        """短距离前进，标定底盘运动在世界系中的方向。"""
        p0, _ = self._base_pose()
        y0 = self._yaw()
        a = self._zero(base_mode=1.0)
        a[6] = self._hold_gripper_val(gripper)
        a[7] = 1.0
        for _ in range(6):
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        p1, _ = self._base_pose()
        disp = (p1 - p0)[:2]
        if np.linalg.norm(disp) > 0.005:
            self._fwd_offset = np.arctan2(disp[1], disp[0]) - y0
        else:
            self._fwd_offset = 0.0
        return self._fwd_offset

    @tool
    def navigate_to(
        self, xy: Annotated[list[float], Field(min_length=2, max_length=2)], tol: float = 0.2, max_steps: int = 300, gripper: float | str = "hold"
    ) -> ToolResult:
        """Drive to world XY while holding the arm; hold preserves finger width.
        Set tol to the desired approach distance plus object radius.

        Args:
            xy: World-frame target [x, y] in meters (z ignored if provided)
            tol: Distance threshold to stop, m (default 0.20)
            max_steps: Step budget (default 300)
            gripper: Gripper while driving: +1 close, -1 open, or 'hold' (default 'hold')
        """
        self._vla_desync = True
        target = np.asarray(xy[:2], dtype=np.float64)
        target_q = float(self.env.gripper_qpos[0])
        if self._fwd_offset is None:
            self._calibrate_forward(self._resolve_grip(gripper, target_q))
        start = self._base_pose()[0][:2].copy()
        for index in range(max_steps):
            bp, _ = self._base_pose()
            to = target - bp[:2]
            distance = float(np.linalg.norm(to))
            if distance < tol:
                self._pos_jac = None  # base moved -> recalibrate arm
                moved = float(np.linalg.norm(bp[:2] - start))
                return ToolResult(
                    data={"ok": True, "steps": index, "final_dist": distance, "moved": moved, "start_pos": start.tolist(), "base_pos": bp.tolist()}
                )
            world_dir = np.arctan2(to[1], to[0])
            cur_forward = self._yaw() + self._fwd_offset
            dyaw = (world_dir - cur_forward + np.pi) % (2 * np.pi) - np.pi
            a = self._zero(base_mode=1.0)
            a[6] = self._resolve_grip(gripper, target_q)
            if abs(dyaw) > 0.30:  # turn to face the target
                a[9] = float(np.sign(dyaw))
            else:  # drive forward + small steer
                a[7] = 1.0
                a[9] = float(np.clip(dyaw * 1.5, -0.4, 0.4))
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        bp, _ = self._base_pose()
        self._pos_jac = None
        moved = float(np.linalg.norm(bp[:2] - start))
        # stuck = ran out of steps having barely moved (rammed a fixture, no path-planning)
        return ToolResult(
            data={
                "ok": False,
                "steps": max_steps,
                "final_dist": float(np.linalg.norm(target - bp[:2])),
                "moved": moved,
                "stuck": moved < 0.12,
                "start_pos": start.tolist(),
                "base_pos": bp.tolist(),
            }
        )

    def dump_success_criteria(self):
        """返回任务及其辅助谓词定义的原生成功条件。"""
        return self.env.get_success_criteria_text()

    def task_progress(self):
        """返回任务成功条件对应的数值进度。"""
        try:
            return self.env.get_task_progress()
        except Exception:
            return {}

    def current_state_dict(self) -> dict:
        """返回本体、任务和成功状态，不包含物体坐标。"""
        o = self.env.current_raw_obs
        return {
            "task_language": o.get("language", self.env.get_task_language()) or "",
            "success": self.env.check_success(),
            # NUMERIC progress toward success (counters/sub-predicates the env's own
            # _check_success computes) so the agent has a feedback loop, not just a bool.
            "task_progress": self.task_progress(),
            "robocasa_terminated": self.env.terminated,
            "state": {
                "robot0_eef_pos": self.env.eef_pos.tolist(),
                "robot0_eef_quat": self.env.eef_quat.tolist(),
                "robot0_gripper_qpos": self.env.gripper_qpos.tolist(),
                "robot0_base_pos": np.asarray(o["robot0_base_pos"]).tolist(),
                "robot0_base_quat": np.asarray(o["robot0_base_quat"]).tolist(),
            },
        }

    def run_rldx_skill(self, base_clip, max_chunks, use_prompt, prompt, force_reset, n_action_steps, settle_patience, settle_eps):
        """使用环境当前完整任务语言执行 RLDX。"""
        del use_prompt  # Accepted for compatibility with historical task recipes.
        configured_max_chunks = os.environ.get("RLDX_MAX_CHUNKS")
        if configured_max_chunks is not None:
            max_chunks = int(configured_max_chunks)
        configured_action_steps = os.environ.get("RLDX_ACTION_STEPS_PER_CHUNK")
        if configured_action_steps is not None:
            n_action_steps = int(configured_action_steps)
        configured_settle_patience = os.environ.get("RLDX_SETTLE_PATIENCE")
        if configured_settle_patience is not None:
            settle_patience = int(configured_settle_patience)
        for name, value in (("max_chunks", max_chunks), ("n_action_steps", n_action_steps), ("settle_patience", settle_patience)):
            if value < 1:
                return {"error": f"{name} must be positive; VLA was not executed"}
        task_lang = self.env.current_raw_obs.get("language") or self.env.get_task_language()
        if not task_lang:
            return {"error": "RoboCasa task language is unavailable; VLA was not executed", "effective_prompt": "", "prompt_overridden": False}

        prompt_overridden = prompt != task_lang
        # Auto-reseed history if a non-VLA primitive ran since the last VLA call
        # (read _vla_desync BEFORE clearing it)
        fr = bool(force_reset) or self._vla_desync
        self._vla_desync = False
        result = self._rldx.run(
            task_lang,
            max_chunks,
            n_action_steps,
            base_clip=base_clip,
            settle_patience=settle_patience,
            settle_eps=settle_eps,
            force_reset=fr,
            recording=self._recording,
            record_frame=self.record_frame,
        )
        result["effective_prompt"] = task_lang
        result["effective_max_chunks"] = max_chunks
        result["effective_n_action_steps"] = n_action_steps
        result["effective_settle_patience"] = settle_patience
        result["prompt_overridden"] = prompt_overridden
        if prompt_overridden:
            result["requested_prompt"] = prompt
        return result

    @tool
    def reset(self) -> ToolResult:
        """Restart the episode (new layout / object placement sampled). Arm and base calibration are invalidated on reset. DISABLED in no-reset / matched evaluation — the policy must solve the scene in one shot. Only available in EXPLORE mode when RLDX_ALLOW_RESET is enabled."""
        if not self._allow_reset:
            return ToolResult(
                data={"error": ("reset is DISABLED in this run (no-reset/matched evaluation). Solve the scene in one shot; do not restart the episode.")}
            )
        # EXPLORE MODE: restart the episode for a fresh attempt. New layout/
        # object placement sampled; arm/base calibration is invalidated.
        self._vla_desync = True
        self.env.reset()
        self._pos_jac = None
        self._fwd_offset = None
        self._rldx.reset_session()
        return ToolResult(data={"ok": True, "reset": True, "eef": self.env.eef_pos.tolist()})

    @tool(exclude=("use_prompt",))
    def rldx_skill(
        self,
        base_clip: float | None = None,
        max_chunks: int = 70,
        use_prompt=None,
        *,
        prompt: str,
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ) -> ToolResult:
        """Run closed-loop RLDX with arm and base motion. Copy complete live task_language verbatim.
        Do not insert manual primitives between VLA calls; they invalidate frame history.

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default null = no clamp)
            max_chunks: Action-chunk budget (default 70)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        data = self.run_rldx_skill(base_clip, max_chunks, use_prompt, prompt, force_reset, n_action_steps, settle_patience, settle_eps)
        return ToolResult(data=data)

    @tool(exclude=("use_prompt",))
    def rldx_arm(
        self,
        base_clip: float | None = 0.1,
        max_chunks: int = 70,
        use_prompt=None,
        *,
        prompt: str,
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ) -> ToolResult:
        """Run closed-loop RLDX with base motion limited by base_clip. Copy complete live task_language verbatim.
        Do not insert manual primitives between VLA calls.

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default 0.1 = small)
            max_chunks: Action-chunk budget (default 70)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        data = self.run_rldx_skill(base_clip, max_chunks, use_prompt, prompt, force_reset, n_action_steps, settle_patience, settle_eps)
        return ToolResult(data=data)
