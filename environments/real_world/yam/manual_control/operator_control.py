# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 处理现场操作员确认记录与控制接口。
"""管理现场操作员凭据，不作为代理工具或结论接口。"""

from __future__ import annotations
import argparse
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from environments.real_world.yam.robot_connection_and_control.load_robot_settings import load_mapping


def write_receipt(path: str | Path, *, episode_id: str, event: str, note: str) -> dict:
    if event not in {"ready", "success", "failure", "abort", "release_left", "release_right"}:
        raise ValueError("event must be ready, success, failure, abort, release_left, or release_right")
    if not episode_id or not note.strip():
        raise ValueError("episode_id and operator note are required")
    receipt = {"episode_id": episode_id, "event": event, "source": "operator_local", "request_id": uuid.uuid4().hex, "created_at_s": time.time(), "note": note}
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".receipt-")
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(receipt, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return receipt


def read_receipt(path: str | Path | None) -> dict | None:
    if not path:
        return None
    try:
        value = json.loads(Path(path).expanduser().read_text())
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError("operator receipt must be a JSON object")
    if value.get("event") not in {"ready", "success", "failure", "abort", "release_left", "release_right"}:
        raise ValueError("operator receipt has invalid event")
    for key in ("episode_id", "request_id", "note"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f"operator receipt.{key} must be a nonempty string")
    if value.get("source") != "operator_local":
        raise ValueError("operator receipt.source must be operator_local")
    return value


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "--robot-config", default=None, help="YAM robot YAML (defaults to environments/real_world/yam/robot_connection_and_control/robot_settings.example.yaml)"
    )
    argument_parser.add_argument("--endpoint", default="http://127.0.0.1:8110")
    argument_parser.add_argument("--episode-id", help="Current ID from status; required for mutations")
    argument_parser.add_argument(
        "--event",
        default="status",
        choices=("status", "ready", "start", "success", "failure", "abort", "recover_up", "release_gripper", "reset_pose", "shutdown"),
    )
    argument_parser.add_argument(
        "--command", choices=("/done", "/success", "/failure", "/abort"), help="Operator command aliases; /done marks the scene ready without starting motion"
    )
    argument_parser.add_argument("--note", default="")
    argument_parser.add_argument("--arm", choices=("left", "right"))
    argument_parser.add_argument("--distance-m", type=float, default=0.04)
    command_line_options = argument_parser.parse_args()
    if command_line_options.command:
        if command_line_options.event != "status":
            argument_parser.error("use --command or --event, not both")
        command_line_options.event = {"/done": "ready", "/success": "success", "/failure": "failure", "/abort": "abort"}[command_line_options.command]
    from harnessvla.utils.rpc import make_rpc_client

    rpc_client = make_rpc_client(command_line_options.endpoint)
    if command_line_options.event == "status":
        _, info = rpc_client.call("env.read_control_state", timeout_s=120)
        print(json.dumps(info["episode_status"], default=str, ensure_ascii=False))
        return
    if command_line_options.event in {"reset_pose", "shutdown"}:
        method = "env.reset_to_configured_qpos" if command_line_options.event == "reset_pose" else "shutdown"
        print(json.dumps(rpc_client.call(method, timeout_s=180), ensure_ascii=False))
        return
    if not command_line_options.episode_id or not command_line_options.note.strip():
        argument_parser.error("--episode-id and --note are required for operator events")
    path = load_mapping(command_line_options.robot_config).get("operator_receipt_path")
    if not path:
        argument_parser.error("robot config must set operator_receipt_path")
    if command_line_options.event in {"recover_up", "release_gripper"} and command_line_options.arm is None:
        argument_parser.error("recovery requires --arm")
    receipt_event = "ready" if command_line_options.event in {"start", "recover_up"} else command_line_options.event
    if command_line_options.event == "release_gripper":
        receipt_event = f"release_{command_line_options.arm}"
    receipt = write_receipt(path, episode_id=command_line_options.episode_id, event=receipt_event, note=command_line_options.note)
    if command_line_options.event == "release_gripper":
        print(
            json.dumps(
                rpc_client.call(
                    "env.release_gripper", args=[command_line_options.arm], kwargs={"expected_episode_id": command_line_options.episode_id}, timeout_s=15
                ),
                ensure_ascii=False,
            )
        )
    elif command_line_options.event == "recover_up":
        print(
            json.dumps(
                rpc_client.call(
                    "env.recover_up",
                    args=[command_line_options.arm, command_line_options.distance_m],
                    kwargs={"expected_episode_id": command_line_options.episode_id},
                    timeout_s=120,
                ),
                ensure_ascii=False,
            )
        )
    elif command_line_options.event == "start":
        rpc_response = rpc_client.call("env.reset", timeout_s=120)
        print(json.dumps(rpc_response[1]["episode_status"], default=str, ensure_ascii=False))
    else:
        if command_line_options.event == "abort":
            rpc_client.call("env.request_stop", timeout_s=5)
        print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
