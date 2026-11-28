# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 从 states.json 和步骤意图标注生成可回放的视觉计划卡。
"""根据状态记录和动作标注生成视觉 Flash 卡。"""

from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from environments.real_world.franka.recorded_task_replay.recorded_states_and_poses import (
    ACTIONS,
    RecordedState,
    checked_result,
    fingerprint,
    localize,
    tcp_pose,
    validate_card,
)


def generate(run_dir: str | Path, annotations: dict, *, robot: str, task: str, molmo: Any, human_verdict: str) -> dict:
    """定位标注的原始动作并保留原语顺序。"""
    if human_verdict != "success":
        raise ValueError("only human-confirmed success may generate a Flash plan")
    provenance_path = Path(run_dir) / "recording_fingerprint.json"
    if not provenance_path.is_file():
        raise ValueError("source recording lacks calibration provenance; re-record the attempt")
    requirements = fingerprint()
    if json.loads(provenance_path.read_text()) != requirements:
        raise ValueError("configuration or calibration changed since recording; re-record the attempt")
    state = RecordedState(run_dir)
    outcome_path = Path(run_dir) / "flash_outcome.json"
    if outcome_path.exists() and json.loads(outcome_path.read_text()).get("done") is not True:
        raise ValueError("source replay did not succeed")
    if robot not in {"franka", "dual_franka"}:
        raise ValueError("unsupported robot")
    transcript = list(Path(run_dir).glob("transcript_*.json"))
    for path in transcript:
        record = json.loads(path.read_text())
        if (record.get("finish") or {}).get("status") in {"failure", "stuck"}:
            raise ValueError("agent reported failure; select a successful attempt")
    plan = []
    for row in state.steps[1:]:
        command = row.get("command")
        if not command:
            raise ValueError(f"missing command at step {row['step_idx']}")
        action = command["action"]
        if action == "request_operator_verdict":
            checked_result(row.get("result"))
            if row["result"].get("status") in {"failure", "abort"}:
                raise ValueError("source operator reported failure")
            continue
        if action == "request_scene_reset":
            checked_result(row.get("result"))
            if row["result"].get("scene_reset_confirmed") is not True:
                raise ValueError("source scene reset was not confirmed")
            checked_result(row["result"].get("robot_reset"))
            if plan:
                raise ValueError("source contains multiple attempts; select one successful attempt")
            continue
        if action in {"flash_observe", "observe_for_verdict"}:
            checked_result(row.get("result"))
            continue
        if action not in ACTIONS:
            raise ValueError(f"unsupported source action {action}; select one clean attempt")
        checked_result(row.get("result"))
        step = row["step_idx"]
        args = {key: value for key, value in command.items() if key != "action"}
        entry = {"source_step": step, "action": action, "arguments": args}
        if action in {"move_delta", "rotate_delta"}:
            annotation = annotations.get(str(step))
            if not annotation:
                raise ValueError(f"step {step} requires a motion intent annotation")
            before = tcp_pose(state.get(step - 1).state, robot, args.get("arm"))
            after = tcp_pose(row["state"], robot, args.get("arm"))
            entry["intent"] = annotation.get("intent", "")
            if action == "move_delta":
                anchor = {"phrase": annotation["phrase"], "camera": annotation["camera"]}
                point = localize(state, robot, anchor, molmo, step=step - 1, arm=args.get("arm"))
                entry.update(anchor=anchor, offset_xyz=(after[:3] - point).tolist(), reference_xyz=point.tolist())
            else:
                entry.update(rotation_mode=annotation["rotation_mode"], reference_quaternion=before[3:].tolist(), target_quaternion=after[3:].tolist())
        plan.append(entry)
    card = {
        "version": 1,
        "robot": robot,
        "task": task,
        "human_verdict": human_verdict,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "source": {"run_dir": str(Path(run_dir).resolve()), "states_sha256": hashlib.sha256((Path(run_dir) / "states.json").read_bytes()).hexdigest()},
        "requirements": requirements,
        "plan": plan,
    }
    return validate_card(card)


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--run-dir", required=True, type=Path)
    argument_parser.add_argument("--annotations", required=True, type=Path)
    argument_parser.add_argument("--robot", choices=["franka", "dual_franka"], required=True)
    argument_parser.add_argument("--task", required=True, help="CLI cell tag, e.g. dual_franka_t1")
    argument_parser.add_argument("--robot-config", required=True)
    argument_parser.add_argument("--molmo-endpoint", required=True)
    argument_parser.add_argument("--destination", required=True, type=Path)
    command_line_options = argument_parser.parse_args()
    from environments.real_world.franka.recorded_task_replay.run_replay_plan import ask_human
    from environments.real_world.franka.robot_connection_and_control.load_robot_settings import set_robot_config_path
    from harnessvla.utils.rpc import make_rpc_client
    from harnessvla.visual_perception.molmo_client import MolmoClient

    if command_line_options.destination.exists():
        argument_parser.error("destination already exists; select a new card path")
    verdict = ask_human(f"Source run: {command_line_options.run_dir}. Did this attempt complete the task?", ("success", "failure"))
    set_robot_config_path(command_line_options.robot_config)
    rpc_client = make_rpc_client(command_line_options.molmo_endpoint)
    try:
        card = generate(
            command_line_options.run_dir,
            json.loads(command_line_options.annotations.read_text()),
            robot=command_line_options.robot,
            task=command_line_options.task,
            molmo=MolmoClient(rpc_client),
            human_verdict=verdict,
        )
    finally:
        rpc_client.close()
    command_line_options.destination.parent.mkdir(parents=True, exist_ok=True)
    with command_line_options.destination.open("x") as file_handle:
        json.dump(card, file_handle, indent=2, allow_nan=False)
    from harnessvla.utils.run_logging import get_logger

    get_logger(__name__).info("Saved Flash plan to %s", command_line_options.destination)


if __name__ == "__main__":
    main()
