# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""根据头部/腕部 RGB-D 重新定位并回放已有计划。当前 RoboDojo CLI 校验会拒绝 legacy Flash。"""

import json
import math
from collections.abc import Callable
from pathlib import Path
from environments.simulation.robodojo.recorded_task_replay.locate_mask_target import centroid_pixel
from environments.simulation.robodojo.recorded_task_replay.validate_replay_plan import task_name, validate_plan, vector

pick_attempts = 3
refine_accept = 0.05
max_held_distance = 0.12
max_offset = 0.5


def execute(toolkit, name: str, arguments: dict) -> dict:
    """调用已注册工具，遇到错误或预算耗尽时停止。"""
    result_fields = toolkit.execute_tool(name, arguments).to_dict()
    if not isinstance(result_fields, dict) or result_fields.get("error"):
        raise RuntimeError(f"Flash tool failed: {name}")
    if result_fields.get("truncated"):
        raise RuntimeError("Episode step budget exhausted")
    result = result_fields.get("log", {}).get("result", result_fields)
    if result.get("error") or result.get("terminated"):
        raise RuntimeError(f"Flash action stopped: {name}")
    if name == "move_to" and result.get("reached") is not True:
        raise RuntimeError("Waypoint not reached")
    return result


def locate(toolkit, query: str, camera: str, min_score: float = 0.2) -> list[float]:
    """按记录时相同的掩码质心流程定位目标。"""
    result = execute(toolkit, "segment", {"text_prompt": query, "camera": camera, "min_score": min_score})
    if result.get("found") is not True:
        raise RuntimeError("Anchor not visible")
    row, col = centroid_pixel(result)
    result = execute(toolkit, "back_project", {"row": row, "col": col, "camera": camera})
    return vector(result["world_xyz"])


def held(toolkit, anchor: dict, pick_result: dict) -> bool:
    """同时满足抓取判据和视觉末端邻近条件。"""
    if pick_result.get("success") is not True:
        return False
    observation = toolkit.flash_observation()
    for arm in ("left", "right"):
        state = observation["state"]
        pose = state.get(f"{arm}_ee_pose")
        grip = state.get(f"{arm}_ee_joint_state")
        if pose is None or grip is None or float(grip[0]) >= 0.55:
            continue
        try:
            point = locate(toolkit, anchor["query"], f"cam_{arm}_wrist", anchor["min_score"])
        except RuntimeError:
            continue
        if math.dist(point, vector(list(pose[:3]))) <= max_held_distance:
            return True
    return False


def replay(toolkit, plan: dict, note: Callable[[str], None]) -> dict:
    """执行已校验的冻结计划，不读取任务评测结论。"""
    if not toolkit.eval_fair:
        raise ValueError("Flash replay requires eval-fair mode")
    validate_plan(plan)
    for entry in plan["actions"]:
        if entry["offset"] is not None and math.dist(entry["offset"], [0, 0, 0]) > max_offset:
            raise ValueError("Waypoint offset exceeds Flash safety bound")
    toolkit.flash_observation()
    # Pre-flight: every anchor must be visible before the first motion, and the
    # resolved set is reported back to the caller.
    coarse = {key: locate(toolkit, anchor["query"], "cam_head", anchor["min_score"]) for key, anchor in plan["anchors"].items()}
    count = 0
    previous_move = None

    def move(entry):
        anchor = plan["anchors"][entry["anchor"]]
        # 每次移动前重新定位锚点，避免先前动作移动物体后继续使用旧坐标。
        toolkit.flash_observation()
        point = locate(toolkit, anchor["query"], "cam_head", anchor["min_score"])
        if camera := anchor["refine_camera"]:
            toolkit.flash_observation()
            fine = locate(toolkit, anchor["query"], camera, anchor["min_score"])
            if math.dist(fine, point) > refine_accept:
                raise RuntimeError("Wrist/head anchor disagreement")
            point = fine
        args = {**entry["arguments"], "xyz": [a + b for a, b in zip(point, entry["offset"])]}
        execute(toolkit, "move_to", args)

    for entry in plan["actions"]:
        name = entry["action"]
        note(f"Flash action {count + 1}: {name}")
        if name == "move_to":
            move(entry)
            previous_move = entry
        elif name == "pi0_pick":
            anchor = plan["anchors"][entry["anchor"]]
            for attempt in range(pick_attempts):
                result = execute(toolkit, name, entry["arguments"])
                if held(toolkit, anchor, result):
                    break
                if attempt == pick_attempts - 1 or previous_move is None or previous_move["anchor"] != entry["anchor"]:
                    raise RuntimeError("Grasp not held; replay stopped")
                move(previous_move)
            previous_move = None
        else:
            execute(toolkit, name, entry["arguments"])
            previous_move = None
        count += 1
    return {"done": True, "program": plan["task"], "plan": count, "anchors": len(coarse)}


def load_plan(root: Path, task: str) -> dict:
    """仅从所选记忆目录读取有效任务计划。"""
    task = task_name(task)
    path = root / "flash" / f"{task}_plan.json"
    if path.resolve().parent != (root / "flash").resolve():
        raise ValueError("Flash plan must remain within the selected memory")
    plan = validate_plan(json.loads(path.read_text()))
    if plan["task"] != task:
        raise ValueError("Flash task identity mismatch")
    return plan


def run_flash(toolkit, cell_tag: str, note: Callable[[str], None]) -> dict:
    """读取所选机器人记忆中的任务计划并回放一次。"""
    task = task_name(toolkit._task_name)
    plan = load_plan(toolkit.memory.root, task)
    if not (cell_tag.startswith(f"{task}_l") or cell_tag == f"{task}_random"):
        raise ValueError("Flash task identity mismatch")
    return replay(toolkit, plan, note)
