# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 从已保存的感知和动作轨迹生成冻结的回放计划。
"""导出开发感知与动作轨迹，不复制诊断反馈。"""

import argparse
import json
from pathlib import Path
from environments.simulation.robodojo.recorded_task_replay.locate_mask_target import anchor_method, centroid_pixel
from environments.simulation.robodojo.recorded_task_replay.validate_replay_plan import ACTIONS, task_name, validate_plan, vector


def generate_plan(trace: list[dict], task: str, *, refine_camera: str | None = None) -> dict:
    """将头部掩码质心深度关联到命令偏移。"""
    anchors, actions = {}, []
    segment = None
    measured = None
    for entry in trace:
        name, args, result = entry["action"], entry["arguments"], entry["result"]
        if result.get("error"):
            raise ValueError("Cannot freeze a failed tool call")
        if name == "segment":
            segment = (args, result) if result.get("found") and args.get("camera", "cam_head") == "cam_head" else None
            measured = None
        elif name == "back_project":
            if segment is None or args.get("camera", "cam_head") != "cam_head":
                raise ValueError("Depth must follow head-camera segmentation")
            query = segment[0]["text_prompt"]
            row, col = centroid_pixel(segment[1])
            if (args["row"], args["col"]) != (row, col):
                raise ValueError("Depth pixel must be the segmentation mask centroid")
            measured = (query, vector(result["world_xyz"]))
            anchor = {"query": query, "method": anchor_method, "refine_camera": refine_camera, "min_score": segment[0].get("min_score", 0.2)}
            if query in anchors and anchors[query] != anchor:
                raise ValueError("A symbolic anchor must retain its segmentation threshold")
            anchors[query] = anchor
        elif name in ACTIONS:
            if measured is None:
                raise ValueError("Each action requires a fresh measured symbolic anchor")
            query, xyz = measured
            arguments = dict(args)
            offset = None
            if name == "move_to":
                target = vector(arguments.pop("xyz"))
                offset = [round(a - b, 8) for a, b in zip(target, xyz)]
            actions.append({"action": name, "arguments": arguments, "anchor": query, "offset": offset})
            segment = measured = None
        else:
            raise ValueError(f"Unsupported recorded action: {name}")
    return validate_plan({"version": 2, "task": task_name(task), "anchors": anchors, "actions": actions})


def trace_from_states(manifest: dict) -> list[dict]:
    """读取动作记录及其前置感知记录。"""
    trace = []
    for record in manifest["steps"]:
        command = record.get("command")
        if not command:
            continue
        trace.extend(record.get("extras", {}).get("perception", []))
        name = command["action"]
        if name not in {*ACTIONS, "place_in_bin", "stabilize"}:
            continue
        trace.append({"action": name, "arguments": {key: value for key, value in command.items() if key != "action"}, "result": record["result"]})
    return trace


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--trace", type=Path, required=True)
    argument_parser.add_argument("--task", required=True)
    argument_parser.add_argument("--destination", type=Path, required=True)
    argument_parser.add_argument("--refine-camera", choices=["cam_left_wrist", "cam_right_wrist"])
    command_line_options = argument_parser.parse_args()
    trace = json.loads(command_line_options.trace.read_text())
    if isinstance(trace, dict):
        trace = trace_from_states(trace)
    plan = generate_plan(trace, command_line_options.task, refine_camera=command_line_options.refine_camera)
    command_line_options.destination.mkdir(parents=True, exist_ok=True)
    with (command_line_options.destination / f"{plan['task']}_plan.json").open("x") as file_handle:
        json.dump(plan, file_handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
