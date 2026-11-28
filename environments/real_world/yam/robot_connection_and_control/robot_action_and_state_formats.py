# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义不依赖硬件实例的 YAM 传输和策略数据约定。"""

from dataclasses import dataclass
import numpy as np

yam_camera_names = ("top", "left", "right")
yam_status_keys = ("eval_success", "take_action_cnt", "step_lim", "actual_seed", "episode_id")


@dataclass(frozen=True)
class YamModelSpec:
    policy_name: str = "pi05_yam_joint"
    camera_order: tuple[str, ...] = yam_camera_names
    state_layout: str = "qpos14"
    action_layout: str = "qpos14"
    action_horizon: int = 30
    use_length: int = 5
    control_hz: int = 30


model_spec = YamModelSpec()


def env_runtime_contract(*, task_id: int, seed: int = 0, max_episode_steps: int = 1000, joint_servo: dict | None = None) -> dict:
    runtime_contract = {
        "runtime": "yam_real_env",
        "task_id": task_id,
        "seed": int(seed),
        "seed_mode": "label_only",
        "action_layouts": ["qpos14"],
        "execution": {
            "reset": True,
            "step": True,
            "chunk_step": True,
            "action_layouts": ["qpos14"],
            "chunk_step_all_frames": True,
            "step_limit": int(max_episode_steps),
            "control_hz": 30,
        },
        "extensions": {
            "render_camera": {"camera_names": list(yam_camera_names), "metric_depth": True},
            "get_camera_meta": True,
            "get_task_language": True,
            "plan_arm_path": True,
            "observe": True,
            "request_stop": True,
        },
    }
    if joint_servo is not None:
        from environments.real_world.yam.robot_connection_and_control.correct_joint_positions import JointServoConfig

        runtime_contract["execution"]["joint_servo"] = JointServoConfig.from_config(joint_servo).as_dict()
    return runtime_contract


def vla_runtime_contract() -> dict:
    """返回 YAM Pi0.5 服务必须满足的标识。"""
    return {
        "runtime": "yam_vla",
        "policy_name": model_spec.policy_name,
        "camera_order": list(model_spec.camera_order),
        "state_layout": model_spec.state_layout,
        "action_layout": model_spec.action_layout,
        "action_dim": 14,
        "action_horizon": model_spec.action_horizon,
        "use_length": model_spec.use_length,
    }


def validate_actions(actions, *, action_type="qpos") -> np.ndarray:
    if action_type != "qpos":
        raise ValueError("YAM accepts only absolute qpos14 actions (action_type='qpos')")
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim == 1:
        array = array[None]
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != 14:
        raise ValueError(f"YAM actions must be [N,14], N >= 1; got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("YAM actions must be finite")
    if np.any((array[:, [6, 13]] < 0) | (array[:, [6, 13]] > 1)):
        raise ValueError("YAM grippers must be in [0,1], 0=closed, 1=open")
    return array
