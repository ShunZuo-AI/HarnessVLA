# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""efe 接入，通过 RPC 连接环境服务，转发观测、重置和动作请求。"""

from __future__ import annotations
import json
import math
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any
import numpy as np

# The protocol fixes the longest interpolation step per row; the service spec
# carries no field for it.
max_dt_s = 0.5
done_action = "done"
# 协议 2.1/2.3 的时序和客户端接口不同，需要独立适配器。
supported_protocols = ("eai-standard/2.2", "eai-standard/2.4")
# Reset and finish restart or end a whole episode; they get the protocol's
# longer operation timeout rather than the request timeout.
service_post_timeout_s = 600


class EfeEnvClient:
    """校验并访问单个 EFE 回合。"""

    def __init__(self, *, base_url: str | None = None, connect_timeout_s: float = 3600.0, deadline: float | None = None, robot: Any | None = None) -> None:
        if robot is not None:
            if base_url is not None:
                raise ValueError("Pass either base_url or robot, not both.")
        started_at = time.monotonic()
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be finite.")
        if deadline is not None and deadline <= started_at:
            raise TimeoutError("The EFE trial deadline expired before connection.")
        if deadline is not None:
            connect_timeout_s = min(connect_timeout_s, deadline - started_at)
        if connect_timeout_s <= 0 or not math.isfinite(connect_timeout_s):
            raise ValueError("connect_timeout_s must be positive and finite.")
        if robot is None:
            from rcb_client import Robot

            robot = Robot(base_url, timeout=connect_timeout_s)
        self._robot = robot
        self._deadline = deadline
        # rcb_client exposes no public reset/finish endpoint or request-timeout
        # hook. Keep its private RCB1 post method as the narrow adapter point.
        self._robot_post = robot._post
        # 限制客户端内部 HTTP 超时，避免任务预算耗尽后仍执行长动作。
        robot._post = self._post_with_deadline
        client_base = robot.base
        resolved_base = client_base or base_url
        self._base_url = resolved_base.rstrip("/") if resolved_base else None
        self._spec = robot.spec()
        self._validate_spec(self._spec)
        self._done = False
        self.done_reason: str | None = None
        self.last_meta: dict[str, Any] = {}
        self.submit_calls = 0
        self.observe_calls = 0
        self.control_steps = 0
        self.reset_calls = 0
        self.finish_calls = 0
        self._resets_left: int | None = None

    @property
    def spec(self) -> dict[str, Any]:
        """返回运行任务的服务能力描述。"""
        return self._spec

    @property
    def done(self) -> bool:
        """判断响应是否报告回合结束。"""
        return self._done

    @property
    def reset_budget(self) -> int:
        """返回任务允许的重置次数，未允许时为零。"""
        return int((self._spec.get("budget") or {}).get("reset") or 0)

    @property
    def resets_left(self) -> int:
        """读取服务报告的剩余重置额度。"""
        if self._resets_left is not None:
            return self._resets_left
        return max(self.reset_budget - self.reset_calls, 0)

    def set_deadline(self, deadline: float | None) -> None:
        """设置本次试验服务调用的单调截止时间。"""
        self._deadline = deadline

    @property
    def remaining_s(self) -> float | None:
        """返回试验剩余秒数，无限制时返回 None。"""
        if self._deadline is None:
            return None
        return self._deadline - time.monotonic()

    @property
    def success_hidden(self) -> bool:
        """判断任务是否隐藏成功状态并由代理主动结束。"""
        signal = self._spec.get("success_signal")
        return isinstance(signal, str) and (signal == "hidden" or signal.startswith("hidden:"))

    @property
    def control_hz(self) -> float:
        """返回服务执行动作块的控制频率。"""
        return float(self._spec["control_hz"])

    @property
    def control_period_s(self) -> float:
        """返回单个控制步的持续时间。"""
        return 1.0 / self.control_hz

    def observe(self, cameras: list[str] | None = None, *, depth: bool = False, video: str = "frames") -> Any:
        """读取图像和本体状态，不推进时间或运动。"""
        self._raise_if_done("observe")
        cameras = self._validated_cameras(cameras)
        result = self._bounded_call(self._robot.get_obs, cameras=cameras, seconds=0, depth=True if depth else None, video=video)
        self.observe_calls += 1
        self._record_state(result.meta)
        return result

    def submit(self, action_type: str, actions: Any, *, dt: float | None = None, cameras: list[str] | None = None, video: str = "none") -> Any:
        """执行经校验的动作块。"""
        self._raise_if_done("submit")
        cameras = self._validated_cameras(cameras)
        action_spec = self._action_spec(action_type)
        rows = self._validate_actions(action_type, action_spec, actions)
        resolved_dt = None if action_type == done_action else self._resolve_dt(dt, len(rows))
        result = self._bounded_call(self._robot.submit, action_type, rows, dt=resolved_dt, cameras=cameras, video=video)
        self.submit_calls += 1
        self.control_steps += int(result.meta.get("control_steps_chunk") or 0)
        self._record_state(result.meta)
        return result

    def status(self) -> dict[str, Any]:
        """返回服务调用、步骤和回合计数。"""
        status = self._bounded_call(self._robot.status)
        # 外部 shell 可重置环境，服务快照必须覆盖本地结束状态。
        self._record_state(status, authoritative=True)
        return status

    def wait_ready(self, timeout_s: float = 600.0) -> dict[str, Any]:
        """等待崩溃服务恢复当前回合，先读取状态再继续动作。"""
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        remaining = self.remaining_s
        if remaining is not None:
            if remaining <= 0:
                raise TimeoutError("The trial budget is exhausted; no further service call can run.")
            timeout_s = min(timeout_s, remaining)
        status = self._bounded_call(self._robot.wait_ready, timeout=timeout_s)
        self._record_state(status)
        return status

    def reset(self, *, cameras: list[str] | None = None) -> dict[str, Any]:
        """放弃当前尝试，从冻结初始状态重新开始回合。"""
        if self.reset_budget <= 0:
            raise ValueError("This task declares no reset budget")
        if self._done and not self._reset_allowed_after_end():
            raise RuntimeError(f"Cannot reset: the episode ended ({self.done_reason or 'no reason reported'})")
        cameras = self._validated_cameras(cameras)
        metadata: dict[str, Any] = {"video": "none"}
        if cameras is not None:
            metadata["cameras"] = list(cameras)
        result = self._bounded_call(self._service_post, "/reset", metadata, [], service_post_timeout_s)
        self.reset_calls += 1
        self._done = False
        self.done_reason = None
        self.last_meta = {}
        self._record_state(result.meta)
        return dict(result.meta)

    def finish(self) -> dict[str, Any]:
        """主动结束回合并读取服务状态，评分由验证器完成。"""
        if not self.success_hidden:
            raise ValueError("This task does not use agent-ended episodes")
        if self._done:
            raise RuntimeError(f"Cannot finish: the episode ended ({self.done_reason or 'no reason reported'})")
        if self._base_url is None:
            raise RuntimeError("The service client has no base URL")
        remaining = self.remaining_s
        timeout_s = 60.0 if remaining is None else min(60.0, remaining)
        status = self._bounded_call(self._post_json, f"{self._base_url}/finish", {}, timeout_s)
        self.finish_calls += 1
        self._done = True
        self.done_reason = status.get("reason") or "finished"
        self._record_state(status)
        return status

    def ik(self, targets: dict[str, list[float]], *, seed: list[float] | None = None) -> dict[str, Any]:
        """计算目标工具位姿的逆运动学，不移动机器人。"""
        kinematics = self._spec.get("kinematics")
        if not kinematics:
            raise ValueError("The service exposes no kinematics")
        known = set(kinematics["ik_targets"])
        unknown = sorted(set(targets) - known)
        if unknown:
            raise ValueError(f"Unknown IK targets: {unknown}. Known: {sorted(known)}")
        for frame, pose in targets.items():
            array = np.asarray(pose, dtype=np.float64)
            if array.shape != (7,):
                raise ValueError(f"IK target {frame} needs 7 values, got {array.shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"IK target {frame} has non-finite values")
        joint_names = kinematics.get("joint_names") or []
        if seed is not None:
            seed_array = np.asarray(seed, dtype=np.float64)
            if seed_array.ndim != 1 or seed_array.shape[0] != len(joint_names):
                raise ValueError(f"IK seed needs {len(joint_names)} joint positions, got {seed_array.shape}")
            if not np.isfinite(seed_array).all():
                raise ValueError("IK seed has non-finite values")
        return self._bounded_call(self._robot.ik, targets, seed=None if seed is None else list(seed))

    def _bounded_call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """截止时停止等待；超时写入结果不确定，禁止自动重发。"""
        remaining = self.remaining_s
        if remaining is None:
            return function(*args, **kwargs)
        if remaining <= 0:
            raise TimeoutError("The trial budget is exhausted; no further service call can run.")

        outcome: dict[str, Any] = {}

        def invoke() -> None:
            try:
                outcome["value"] = function(*args, **kwargs)
            except BaseException as exception:  # re-raised in the calling thread
                outcome["error"] = exception

        worker = threading.Thread(target=invoke, daemon=True)
        worker.start()
        worker.join(remaining)
        if worker.is_alive():
            raise TimeoutError(f"The service call exceeded the remaining trial budget ({remaining:.1f} s).")
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")

    def _service_post(self, path: str, meta: dict[str, Any], parts: list[Any], timeout_s: float | None = None) -> Any:
        """使用客户端原生 HTTP 辅助接口发送请求。"""
        timeout = service_post_timeout_s if timeout_s is None else timeout_s
        remaining = self.remaining_s
        if remaining is not None:
            if remaining <= 0:
                raise TimeoutError("The trial budget is exhausted; no further service call can run.")
            timeout = min(timeout, remaining)
        return self._robot_post(path, meta, parts, timeout)

    def _post_with_deadline(self, path: str, meta: dict[str, Any], parts: list[Any], timeout: float) -> Any:
        """将原生请求超时限制在试验剩余时间内。"""
        remaining = self.remaining_s
        if remaining is not None:
            if remaining <= 0:
                raise TimeoutError("The trial budget is exhausted; no further service call can run.")
            timeout = min(timeout, remaining)
        return self._robot_post(path, meta, parts, timeout)

    @staticmethod
    def _post_json(url: str, payload: dict[str, Any], timeout_s: float = 60.0) -> dict[str, Any]:
        """发送 JSON 请求并解码响应。"""
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exception:
            detail = exception.read().decode(errors="replace")[:300]
            raise RuntimeError(f"POST {url} failed with {exception.code}: {detail}") from exception

    def _validated_cameras(self, cameras: list[str] | None) -> list[str] | None:
        """校验相机名称后返回相机列表。"""
        if cameras is None:
            return None
        unknown = [name for name in cameras if name not in self._spec["cameras"]]
        if unknown:
            raise ValueError(f"Unknown cameras: {unknown}. Known: {sorted(self._spec['cameras'])}")
        return list(cameras)

    @staticmethod
    def _validate_spec(spec: dict[str, Any]) -> None:
        protocol = spec.get("protocol")
        if protocol not in supported_protocols:
            raise ValueError(
                f"Unsupported EFE service protocol {protocol!r}; this adapter "
                f"handles {list(supported_protocols)}. ``2.1`` and ``2.3`` "
                "publish ``control_dt`` and a different ``rcb_client``."
            )
        for key in ("action_types", "cameras", "control_hz", "max_chunk_s"):
            if key not in spec:
                raise ValueError(f"The service spec has no {key!r}: {sorted(spec)}")
        if float(spec["control_hz"]) <= 0:
            raise ValueError("control_hz must be positive")
        if float(spec["max_chunk_s"]) <= 0:
            raise ValueError("max_chunk_s must be positive")

    def _action_spec(self, action_type: str) -> dict[str, Any]:
        # The spec also carries ``not_yet``: a list of unimplemented names.
        action_types = {name: spec for name, spec in self._spec["action_types"].items() if isinstance(spec, dict)}
        if action_type not in action_types:
            raise ValueError(f"Unknown action type {action_type!r}. Available: {sorted(action_types)}")
        spec = action_types[action_type]
        if int(spec["dim"]) != len(spec["layout"]):
            raise ValueError(f"Action type {action_type!r} declares dim {spec['dim']} with {len(spec['layout'])} layout entries")
        return spec

    @staticmethod
    def _validate_actions(action_type: str, spec: dict[str, Any], actions: Any) -> np.ndarray:
        dim = int(spec["dim"])
        array = np.asarray(actions, dtype=np.float64)
        if dim == 0:
            if array.size:
                raise ValueError(f"Action type {action_type!r} takes no actions, got shape {array.shape}")
            return array
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[1] != dim:
            raise ValueError(f"Action type {action_type!r} needs shape (T, {dim}), got {array.shape}")
        if array.shape[0] == 0:
            raise ValueError(f"Action type {action_type!r} needs at least one row")
        layout = list(spec["layout"])
        finite = np.isfinite(array).all(axis=0)
        if not finite.all():
            bad = [name for name, ok in zip(layout, finite, strict=True) if not ok]
            raise ValueError(f"Non-finite action values for {bad}")
        limits = spec.get("limits") or {}
        for column, name in enumerate(layout):
            bounds = limits.get(name)
            if bounds is None:
                continue
            # 连续关节可声明空边界，只校验服务实际提供的限值。
            low = None if bounds[0] is None else float(bounds[0])
            high = None if bounds[1] is None else float(bounds[1])
            values = array[:, column]
            if (low is not None and (values < low).any()) or (high is not None and (values > high).any()):
                raise ValueError(f"Action {name} outside [{low}, {high}]: [{values.min()}, {values.max()}]")
        return array

    def _resolve_dt(self, dt: float | None, rows: int) -> float | None:
        """校验动作行时间间隔，None 表示单个控制周期。"""
        period = self.control_period_s
        if dt is None:
            duration = rows * period
            if duration > float(self._spec["max_chunk_s"]):
                raise ValueError(f"A {rows}-row chunk lasts {duration:.3f} s, over max_chunk_s={self._spec['max_chunk_s']}")
            return None
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"dt must be a positive finite number, got {dt}")
        if dt > max_dt_s:
            raise ValueError(f"dt must be at most {max_dt_s} s, got {dt}")
        periods = dt / period
        if abs(periods - round(periods)) > 1e-6:
            raise ValueError(f"dt must be a whole multiple of the {period:.4f} s control period")
        if rows * dt > float(self._spec["max_chunk_s"]):
            raise ValueError(f"A {rows}-row chunk at dt={dt} lasts {rows * dt:.3f} s, over max_chunk_s={self._spec['max_chunk_s']}")
        return dt

    def _record_state(self, payload: dict[str, Any], *, authoritative: bool = False) -> None:
        """更新服务状态并同步响应中的计数。"""
        previous_reset_calls = self.reset_calls
        episode = payload.get("episode")
        if isinstance(episode, int) and not isinstance(episode, bool) and episode >= 1:
            # The standard-mode protocol numbers its initial episode as 1.
            self.reset_calls = episode - 1
        resets_left = payload.get("resets_left")
        if isinstance(resets_left, int) and not isinstance(resets_left, bool) and resets_left >= 0:
            self._resets_left = resets_left
            if "episode" not in payload and not payload.get("done"):
                self.reset_calls = max(self.reset_budget - resets_left, 0)
        total_steps = payload.get("control_steps_total")
        if isinstance(total_steps, int) and not isinstance(total_steps, bool):
            self.control_steps = total_steps

        if authoritative and self.reset_calls != previous_reset_calls:
            # A direct /reset starts a new episode. Do not attach the prior
            # episode's observation or camera frames to the new one.
            self.last_meta = {}
        self.last_meta = {**self.last_meta, **payload}

        if "done" in payload and (authoritative or payload["done"]):
            self._done = bool(payload["done"])
            self.done_reason = payload.get("reason") if self._done else None

    def _reset_allowed_after_end(self) -> bool:
        """判断当前结束原因是否仍允许重置。"""
        reason = (self.done_reason or "").strip().lower()
        if not reason:
            return True
        return not any(settled in reason for settled in ("success", "goal", "timeout", "timed out", "finished", "agent_finished"))

    def _raise_if_done(self, call: str) -> None:
        if self._done:
            raise RuntimeError(f"Cannot {call}: the episode ended ({self.done_reason or 'no reason reported'})")
