# Copyright 2026 The HarnessVLA Authors.
# SPDX-License-Identifier: Apache-2.0
"""从样例文件或 ROS 2 话题读取一个旋转关节的位置。"""

import math
import subprocess
from pathlib import Path
import yaml

sample_file = Path(__file__).with_name("sample_joint_state.yaml")


def read_joint_state(topic: str, live: bool) -> dict:
    """读取一条带有关节名和位置的消息。"""
    if not live:
        return yaml.safe_load(sample_file.read_text(encoding="utf-8"))
    command = ["ros2", "topic", "echo", topic, "sensor_msgs/msg/JointState", "--once"]
    reply = subprocess.run(command, capture_output=True, text=True, timeout=10)
    if reply.returncode:
        raise RuntimeError(reply.stderr.strip() or f"ros2 exited with status {reply.returncode}")
    return next(message for message in yaml.safe_load_all(reply.stdout) if message)


def joint_angle(state: dict, joint_name: str) -> float:
    """按关节名取出对应的弧度值。"""
    index = state["name"].index(joint_name)
    angle = float(state["position"][index])
    if not math.isfinite(angle):
        raise ValueError(f"Invalid position for {joint_name}: {angle}")
    return angle
