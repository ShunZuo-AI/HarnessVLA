# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""保存、读取和执行 LIBERO Flash 计划，并在执行时重新定位对象。"""

from __future__ import annotations
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
import numpy as np
from environments.simulation.libero.planner_tools import arm_actions_and_observations as libero_tools
from environments.simulation.libero.recorded_task_replay.replay_plan_instructions import build as prompt_for
from environments.simulation.libero.robot_tasks.prepare_task_memory import replay_directory
from harnessvla.robots.components.molmo_client import MolmoClient
from harnessvla.session import EnvState

# 任务标识格式：<family>_<suite>_t<task>_s<seed>。
cell_pattern = re.compile(r"^(10|goal|object|spatial)_(task|swap)_t(\d+)_s(\d+)$")


# 近景与初始定位允许的最大偏差（米）。
refine_accept = 0.05
# 航点关联锚点的最大距离（米）。
max_attach = 0.20
reach = 0.45
max_held = 0.06
# 根据物体高度修正腕部相机视差。
parallax = {"x": (0.0231, 0.0610), "y": (-0.0029, 0.2056)}
pick_attempts = 3
# 抓取成功由 pi0_pick 判定，回放沿用既有阈值。
flash_pick_thresholds = {"lift_thresh": 0.04, "gripper_closed_thresh": 0.07, "gripper_open_thresh": 0.003, "descent_thresh": 0.0}


def profile(state: EnvState, step: int, camera: str, col: float, row: float, spread: int = 45, samples: int = 9):
    """描述目标像素及其剖面线上的深度观测。"""
    points = []
    for offset in np.linspace(-spread, spread, samples):
        found = libero_tools.back_project(row=int(round(row + offset)), col=int(round(col)), step=step, camera=camera, resolution="high", state=state)
        world = found.data.get("world_xyz") if not found.is_error else None
        if isinstance(world, list) and len(world) >= 3 and all(np.isfinite(world[:3])):
            points.append([float(v) for v in world[:3]])
    if not points:
        return None
    array = np.array(points)
    keep = array[array[:, 2] > array[:, 2].max() - 0.03]
    span = float(np.ptp(keep[:, 2]))
    centre = np.median(keep[:, :2], 0)
    return {
        "xy": centre,
        "z_top": float(keep[:, 2].max()),
        "z_span": span,
        "corrected": centre - np.array([parallax["x"][0] + parallax["x"][1] * span, parallax["y"][0] + parallax["y"][1] * span]),
    }


def locate(molmo: MolmoClient, state: EnvState, step: int, camera: str, query: str):
    image = load_camera_image(state, step, camera)
    if image is None:
        return None
    found = molmo.ground(image, query)
    if not found.found:
        return None
    column, row = found.point_xy
    return profile(state, step, camera, column, row)


def held_body(molmo: MolmoClient, state: EnvState, step: int, query: str):
    """在夹爪区域按网格采样，判断夹持内容。"""
    image = load_camera_image(state, step, "wrist")
    if image is None:
        return None
    found = molmo.ground(image, query)
    if not found.found:
        return None
    column, row = found.point_xy
    points = []
    for dc in (-40, 0, 40):
        for dr in (-40, 0, 40):
            got = libero_tools.back_project(row=int(round(row + dr)), col=int(round(column + dc)), step=step, camera="wrist", resolution="high", state=state)
            world = got.data.get("world_xyz") if not got.is_error else None
            if isinstance(world, list) and len(world) >= 3 and all(np.isfinite(world[:3])):
                points.append([float(v) for v in world[:3]])
    if len(points) < 4:
        return None
    array = np.array(points)
    centre = np.median(array[:, :2], 0)
    near = array[np.linalg.norm(array[:, :2] - centre, axis=1) < 0.05]
    if len(near) < 3:
        return None
    span = float(np.ptp(array[:, 2]))
    return {"xy": np.median(near[:, :2], 0) - np.array([parallax["x"][0] + parallax["x"][1] * span, parallax["y"][0] + parallax["y"][1] * span])}


def load_camera_image(state: EnvState, step: int, camera: str):
    name = "agentview_high.png" if camera == "agentview" else "wrist_high.png"
    try:
        return state.load_bytes(name, step=step)
    except Exception:
        return None


def action_result(raw):
    if not isinstance(raw, dict):
        return {}
    log = raw.get("log")
    if isinstance(log, dict) and isinstance(log.get("result"), dict):
        return log["result"]
    return raw


def pick_succeeded(raw) -> bool:
    """返回抓取工具自身给出的成功结论。"""
    return action_result(raw).get("success") is True


def execute(toolkit: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """执行工具动作，并将错误结果转换为异常。"""
    result = toolkit.execute_tool(name, arguments)
    if result.is_error:
        raise RuntimeError(f"{name} failed: {result.data['error']}")
    return result.data


def plans(root: Path) -> Path:
    """检查所选记忆中存在 Flash 计划，同步由入口负责。"""
    if not any(root.glob("*_plan.json")):
        raise FileNotFoundError(
            f"no Flash plans found under {root}; use "
            "python -m environments.simulation.libero.robot_tasks.prepare_task_memory sync --memory-version GPT_5.5_xhigh "
            "and pass its output as --memory-profile local --memory-dir <root>"
        )
    return root


def load(root: Path, plan_name: str) -> dict:
    """读取回放计划及其原始坐标锚点。"""
    plan = json.loads((root / f"{plan_name}_plan.json").read_text())["plan"]
    anchors = json.loads((root / f"{plan_name}_anchors.json").read_text())["anchors"]
    return {
        "plan": plan,
        "reference": {anchor["phrase"]: np.array(anchor["median_xy"]) for anchor in anchors},
        "locator_of": {anchor["phrase"]: anchor["locator"] for anchor in anchors},
    }


def latest_recorded_step(state: EnvState) -> int:
    """读取已记录的最新步骤，不重复采集观测。"""
    step = state.latest_step
    if step is None:
        raise RuntimeError("Flash Mode replay requires an initialized environment")
    return step


def survey_anchors(toolkit, molmo, state, reference, locator_of, opening, note):
    """从初始视图定位可达锚点，并去除重复位置。"""
    live: dict[str, np.ndarray] = {}
    for phrase in reference:
        if locator_of.get(phrase) == "segment":
            # 定位失败时继续尝试其他锚点。
            try:
                found = execute(toolkit, "segment", {"prompt": phrase, "camera": "agentview", "step": opening, "min_score": 0.2})
            except RuntimeError as exc:
                note(f"      {phrase[:26]!r} segmentation failed: {exc}")
                found = {}
            world = found.get("world_xyz")
            xy = np.array(world[:2], dtype=float) if isinstance(world, list) and len(world) >= 2 else None
        else:
            got = locate(molmo, state, opening, "agentview", prompt_for("survey", phrase))
            xy = got["xy"] if got else None
        if xy is None or max(abs(xy[0]), abs(xy[1])) > reach:
            note(f"      {phrase[:26]!r} not located, or out of reach")
            continue
        if any(np.linalg.norm(a - xy) < 0.03 for a in live.values()):
            continue
        live[phrase] = xy
    note("    survey " + "  ".join(f"{p[:18]}=({a[0]:+.3f},{a[1]:+.3f})" for p, a in live.items()))
    return live


def refine_anchors(toolkit, molmo, state, plan, live, locator_of, note) -> None:
    """用腕部近景修正锚点，保留与初始位置一致的读数。"""
    hover = max((s["arguments"]["xyz"][2] for s in plan if s["action"] in {"move_to", "move_pose"} and s["arguments"].get("xyz")), default=0.72)
    for phrase in list(live):
        if locator_of.get(phrase) == "segment":
            continue
        coarse = live[phrase]
        try:
            execute(
                toolkit,
                "move_to",
                {
                    "xyz": [round(float(coarse[0]), 4), round(float(coarse[1]), 4), float(hover)],
                    "gripper": -1,
                    "step_clip": 0.02,
                    "max_steps": 150,
                    "tol": 0.012,
                },
            )
        except Exception:
            continue
        close = locate(molmo, state, latest_recorded_step(state), "wrist", prompt_for("refine", phrase))
        if close is None:
            continue
        gap = float(np.linalg.norm(close["xy"] - coarse))
        if gap > refine_accept:
            note(f"      {phrase[:20]!r} close reading {gap:.3f} away, rejected")
            continue
        note(f"      {phrase[:20]!r} refined by {gap:.3f}")
        live[phrase] = close["xy"]


def replay(toolkit: Any, molmo: MolmoClient, program: dict, note: Callable[[str], None] = lambda _: None) -> dict:
    """在当前场景执行单次尝试计划，抓取失败时跳过搬运。"""
    plan = program["plan"]
    reference = program["reference"]
    locator_of = program["locator_of"]

    state = toolkit.state

    opening = latest_recorded_step(state)
    live = survey_anchors(toolkit, molmo, state, reference, locator_of, opening, note)
    refine_anchors(toolkit, molmo, state, plan, live, locator_of, note)

    offset = np.zeros(2)
    held_phrase = "object"
    recent: list[tuple[str, dict]] = []
    skip_suffix = False
    for entry in plan:
        if bool(toolkit.solved()):
            break
        name = entry["action"]
        arguments = dict(entry["arguments"])
        if skip_suffix:
            # 抓取失败后跳过搬运，避免空夹爪碰倒物体。
            if name == "release":
                skip_suffix = False
                recent.clear()
                continue
            if name != "pi0_pick":
                continue
            skip_suffix = False
        if name in {"move_to", "move_pose"}:
            xyz = arguments.get("xyz") or []
            if len(xyz) != 3:
                continue
            target = np.array(xyz[:2], dtype=float)
            phrase = entry.get("anchor")
            attached = phrase is not None and entry.get("anchor_distance", 9) <= max_attach
            if attached and phrase not in live:
                note(f"      {phrase[:26]!r} unavailable; stopping replay")
                break
            if attached:
                target = live[phrase] + np.array(entry["offset"])
            held = arguments.get("gripper", -1) == 1
            if held:
                target = target - offset
            if max(abs(target[0]), abs(target[1])) > reach:
                continue
            arguments["xyz"] = [round(float(target[0]), 4), round(float(target[1]), 4), float(xyz[2])]
            execute(toolkit, name, arguments)
            latest_recorded_step(state)
        elif name in {"segment", "segment_point"}:
            continue
        elif name in {"pi0_pick", "pi0_doubled"}:
            prompt = str(arguments.get("prompt", ""))
            stripped = re.sub(r"^(pick up|grasp)\s+the\s+", "", prompt, flags=re.I)
            held_phrase = re.split(r"\b(on|in|into|inside|by|and)\b", stripped)[0].strip()
            if name == "pi0_pick":
                arguments.update(flash_pick_thresholds)
            raw = execute(toolkit, name, arguments)
            latest_recorded_step(state)
            if name == "pi0_pick" and not pick_succeeded(raw):
                for _ in range(pick_attempts - 1):
                    if bool(toolkit.solved()):
                        break
                    for again, again_args in recent:
                        execute(toolkit, again, dict(again_args))
                    raw = execute(toolkit, name, dict(arguments))
                    latest_recorded_step(state)
                    if pick_succeeded(raw):
                        break
                if not pick_succeeded(raw):
                    note("      pick unconfirmed, skipping its carry")
                    skip_suffix = True
        elif name == "set_gripper":
            execute(toolkit, name, arguments)
            held_step = latest_recorded_step(state)
            body = held_body(molmo, state, held_step, prompt_for("held", held_phrase))
            eef = np.asarray(state.get(held_step).state["robot0_eef_pos"][:2])
            candidate = body["xy"] - eef if body is not None else None
            if candidate is not None and np.linalg.norm(candidate) <= max_held:
                offset = candidate
                note(f"      held offset ({offset[0]:+.4f},{offset[1]:+.4f})")
            else:
                offset = np.zeros(2)
        elif name == "release":
            execute(toolkit, name, arguments)
            offset = np.zeros(2)
            latest_recorded_step(state)
        else:
            execute(toolkit, name, arguments)
            latest_recorded_step(state)
        if name in {"release", "pi0_pick", "pi0_doubled"}:
            recent.clear()
        elif name in {"move_to", "move_pose", "set_gripper", "rotate_wrist"}:
            recent.append((name, dict(arguments)))
            recent = recent[-6:]

    return {"done": bool(toolkit.solved()), "anchors": len(live), "plan": len(plan)}


def run_flash(toolkit: Any, cell_tag: str, note: Callable[[str], None] = lambda _: None) -> dict:
    """解析任务标识并回放对应程序。"""
    match = cell_pattern.match(cell_tag)
    if not match:
        raise ValueError(f"cannot read the cell tag {cell_tag!r}; expected <family>_<suite>_t<task>_s<seed>")
    # 种子只影响场景布局，相同任务共用回放计划。
    family, suite, task, _ = match.groups()
    key = f"{suite}_t{task}"
    root = plans(replay_directory(toolkit.memory.root))
    plan_name = f"{family}_{key}"
    if not all((root / f"{plan_name}_{suffix}.json").is_file() for suffix in ("plan", "anchors")):
        raise FileNotFoundError(f"no complete Flash plan for {family}/{key} under {root}; both plan and anchors files are required")

    molmo = toolkit.primitives.molmo_client
    if molmo is None:
        raise RuntimeError("no grounder: Flash plans need a Molmo server named by --molmo-endpoint")
    note(f"replaying the {family}/{key} program")
    return {**replay(toolkit, molmo, load(root, plan_name), note), "program": f"{family}/{key}"}
