# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""筛选 VLA 执行轨迹片段，校验动作与观测，将原生记录转换为训练帧。"""

from pathlib import Path
from typing import Any
import numpy as np
from harnessvla.environment_runtime import get_robot_spec
from harnessvla.flywheel.read_trajectory_records import read_array


class UnsupportedActionFormatError(ValueError):
    """表示动作格式缺少训练布局定义。"""


def resolve_action_config(config: dict[str, Any], action_format: str) -> dict[str, Any]:
    """合并通用导出配置和指定动作格式布局。"""
    if not isinstance(action_format, str) or not action_format:
        raise ValueError("Missing or invalid action format")
    try:
        layout = config["layouts"][action_format]
    except KeyError:
        raise UnsupportedActionFormatError(f"Unsupported action format {action_format!r}; supported formats: {', '.join(config['layouts'])}") from None
    return {**config, **layout, "action": {**layout["action"], "format": action_format}}


def successful_prefix(actions: list[dict], config: dict[str, Any]) -> int:
    """截取原生成功前的动作；仅任务成功时保留全部动作。"""
    success = config["success"]
    if success is None:
        return len(actions)
    field = success["field"]
    truncated = success.get("truncated")
    for index, action in enumerate(actions):
        result = action.get("result") or {}
        if result.get("format") != config["result_format"]:
            continue
        outcome = result.get("data") or {}
        if outcome.get(field) is True and not any(key in result.get("missing", {}) for key in ("", f"/{field}")):
            return index + 1
        if truncated and outcome.get(truncated) is True:
            return 0
    return 0


def read_field(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    """读取字段，跳过被标记缺失的字段或父节点。"""
    missing = payload.get("missing", {})
    pointer = ""
    if pointer in missing:
        raise ValueError(f"Missing {payload['format']} data")
    data = payload.get("data")
    for key in path:
        pointer += "/" + key.replace("~", "~0").replace("/", "~1")
        if pointer in missing:
            raise ValueError(f"Missing {payload['format']} field {pointer}")
        try:
            data = data[key]
        except (KeyError, TypeError) as exception:
            raise ValueError(f"Missing {payload['format']} field {pointer}") from exception
    return data


def read_vector(root: Path, payload: dict[str, Any], layout: dict[str, Any]) -> np.ndarray:
    """按声明顺序校验并拼接数值字段。"""
    parts = []
    for field in layout["fields"]:
        value = read_field(payload, field["path"])
        if isinstance(value, dict):
            part = read_array(root, value)
        elif "dtype_from" in field:
            part = np.asarray(value, dtype=parts[field["dtype_from"]].dtype)
        elif "raw_dtype" in layout:
            part = np.asarray(value, dtype=layout["raw_dtype"])
        else:
            raise ValueError(f"Expected an encoded ndarray for {payload['format']} field {field['path']}")
        if part.shape != field["shape"] or not np.isfinite(part).all():
            raise ValueError(f"Invalid {payload['format']} field {field['path']}: expected shape {field['shape']} with finite values, got {part.shape}")
        parts.append(part.reshape(-1))
    return np.concatenate(parts)


def read_actions(root: Path, payload: dict[str, Any], config: dict[str, Any]) -> np.ndarray:
    """读取已执行动作并应用训练数值映射。"""
    payload = payload or {}
    layout = config["action"]
    if payload.get("format") != layout["format"] or payload.get("completeness") != "complete" or payload.get("missing"):
        raise ValueError(f"Missing or unsupported {layout['format']} action payload")
    values = read_vector(root, payload, layout)
    for index, mapping in layout.get("value_maps", {}).items():
        if values[index] not in mapping:
            raise ValueError(f"Invalid {layout['format']} action[{index}]: expected one of {tuple(mapping)}, got {values[index]}")
        values[index] = mapping[values[index]]
    return values


def validate_image(value: dict[str, Any] | None, name: str, *, expected_shape: tuple[int, int, int] | None = None) -> None:
    """校验 uint8 HWC 图像元数据，不加载图像。"""
    value = value or {}
    shape = value.get("shape", [])
    if (
        value.get("$type") not in ("ndarray", "artifact_ref")
        or len(shape) != 3
        or shape[-1] != 3
        or (expected_shape is not None and tuple(shape) != expected_shape)
        or value.get("dtype") != "uint8"
    ):
        raise ValueError(f"Invalid {name} metadata")
    if value["$type"] == "artifact_ref" and (value.get("kind") != "ndarray" or not value.get("path")):
        raise ValueError(f"Invalid {name} artifact reference")


def validate_observation(root: Path, observation: dict[str, Any], config: dict[str, Any]) -> np.ndarray:
    """校验必需观测字段并返回状态，不读取图像。"""
    payload = observation.get("payload") or {}
    if payload.get("format") != config["observation_format"]:
        raise ValueError(f"Expected a {config['observation_format']} observation")
    if "payload" in observation.get("missing", {}):
        raise ValueError("Missing observation payload")
    state = read_vector(root, payload, config["state"])
    for name, field in config["images"].items():
        validate_image(read_field(payload, field["path"]), name, expected_shape=field.get("shape"))
    return state


def read_frame(root: Path, action_record: dict[str, Any], instruction: str, config: dict[str, Any]) -> dict[str, Any]:
    """将已执行动作及其前置观测读取为训练帧。"""
    observation = action_record["before_observation"]
    state = validate_observation(root, observation, config)
    actions = read_actions(root, action_record["action"], config)
    return {
        **{name: read_array(root, read_field(observation["payload"], field["path"])) for name, field in config["images"].items()},
        config["state"]["dataset_key"]: state,
        config["action"]["dataset_key"]: actions,
        "prompt": instruction,
    }


def index_action_positions(actions: list[dict]) -> dict[str, int]:
    """校验动作标识并建立执行顺序索引。"""
    positions = {}
    for index, action in enumerate(actions):
        action_id = action.get("action_id")
        if not isinstance(action_id, str) or not action_id:
            raise ValueError(f"Action at index {index} has no action_id")
        if action_id in positions:
            raise ValueError(f"Duplicate action_id: {action_id}")
        positions[action_id] = index

    return positions


def index_prediction_actions(predictions: list[dict], positions: dict[str, int], stop: int) -> tuple[dict[str, list[dict]], list[dict]]:
    """校验预测记录并关联成功前缀内的已执行动作。"""
    rejected = []
    references = {}
    seen_predictions = set()
    for prediction in predictions:
        prediction_id = prediction.get("prediction_id")
        if not isinstance(prediction_id, str) or not prediction_id or prediction_id in seen_predictions:
            raise ValueError(f"Missing or duplicate prediction_id: {prediction_id}")
        seen_predictions.add(prediction_id)
        try:
            action_ids = prediction["action_ids"]
            if not isinstance(action_ids, list) or any(not isinstance(item, str) for item in action_ids):
                raise ValueError("Prediction action_ids must be a list of IDs")
            if not action_ids or not any(positions.get(item, stop) < stop for item in action_ids):
                continue
            if len(set(action_ids)) != len(action_ids):
                raise ValueError("Prediction repeats an action_id")
            instruction = prediction.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip() or not prediction.get("tool_call_id"):
                raise ValueError("Missing local instruction or tool call")
            if any(key in prediction.get("missing", {}) for key in ("action_ids", "instruction")):
                raise ValueError("Missing prediction data")
            known_positions = [positions[item] for item in action_ids if item in positions]
            if known_positions != sorted(known_positions):
                raise ValueError("Prediction action order differs from execution order")
        except (KeyError, TypeError, ValueError, OSError) as exception:
            rejected.append({"prediction_id": prediction_id, "reason": f"invalid_prediction: {exception}"})
            continue
        for action_id in action_ids:
            if action_id not in positions:
                rejected.append({"prediction_id": prediction_id, "action_id": action_id, "reason": "missing_action_record"})
                continue
            references.setdefault(action_id, []).append(prediction)

    return references, rejected


def validate_predicted_action(trajectory_root: Path, action: dict, prediction: dict, config: dict) -> None:
    """校验预测与动作归属，以及动作前后观测的完整性。"""
    if action.get("source") != "vla":
        raise ValueError("Prediction references a non-VLA action")
    if action.get("tool_call_id") != prediction["tool_call_id"]:
        raise ValueError("Action and prediction belong to different tool calls")
    if any(key in action.get("missing", {}) for key in ("action", "before_observation_id", "after_observation_id")):
        raise ValueError("Missing action or observation reference")
    action_config = resolve_action_config(config, action["action"]["format"])
    read_actions(trajectory_root, action["action"], action_config)
    for side in ("before", "after"):
        observation = action.get(f"{side}_observation")
        observation_id = action.get(f"{side}_observation_id")
        if not observation_id or not isinstance(observation, dict) or observation.get("observation_id") != observation_id:
            raise ValueError(f"Missing or inconsistent {side} observation")
        if side == "before":
            validate_observation(trajectory_root, observation, action_config)


def collect_contiguous_segments(trajectory: dict, config: dict, stop: int, references: dict[str, list[dict]], rejected: list[dict]) -> dict[str, list[dict]]:
    """合并相邻且观测连续的有效 VLA 动作。"""
    actions = trajectory["actions"]
    segments = []
    segment = previous = None
    for index, action in enumerate(actions):
        action_id = action["action_id"]
        claims = references.get(action_id, [])
        if not claims:
            segment = previous = None
            continue
        reason = None
        if index >= stop:
            reason = "after_environment_success"
        elif len(claims) > 1:
            reason = "multiple_predictions_claim_action"
        else:
            prediction = claims[0]
            try:
                validate_predicted_action(trajectory["root"], action, prediction, config)
            except UnsupportedActionFormatError as exception:
                raise UnsupportedActionFormatError(f"{trajectory['root']} action {action_id}: {exception}") from exception
            except (KeyError, TypeError, ValueError, OSError) as exception:
                reason = f"invalid_action: {exception}"

        if reason is not None:
            rejected.extend({"prediction_id": prediction["prediction_id"], "action_id": action_id, "reason": reason} for prediction in claims)
            segment = previous = None
            continue

        consecutive = (
            segment is not None
            and segment["stop_index"] == index
            and segment["instruction"] == prediction["instruction"]
            and previous["action"]["format"] == action["action"]["format"]
            and previous["after_observation"] == action["before_observation"]
        )
        if not consecutive:
            segment = {"start_index": index, "stop_index": index, "instruction": prediction["instruction"]}
            segments.append(segment)
        segment["stop_index"] = index + 1
        previous = action

    return {"segments": segments, "rejected": rejected}


def select_vla_segments(trajectory: dict[str, Any]) -> dict[str, list[dict]]:
    """返回连续 VLA 动作区间及排除原因。"""
    task = trajectory["task"]
    robot = task["config"]["data"]["arguments"].get("robot_name")
    if not isinstance(robot, str) or not robot.isidentifier():
        raise ValueError("Task config must identify a robot_name")
    config = get_robot_spec(robot).flywheel
    if config is None:
        raise ValueError(f"Trajectory data selection is not supported for {robot}")

    actions = trajectory["actions"]
    result = task.get("result") or {}
    stop = 0
    if (result.get("data") or {}).get("environment_success") is True and not any(key in result.get("missing", {}) for key in ("", "/environment_success")):
        stop = successful_prefix(actions, config)
    if not stop:
        return {"segments": [], "rejected": [{"task_id": task["task_id"], "reason": "no_confirmed_environment_success"}]}

    positions = index_action_positions(actions)
    references, rejected = index_prediction_actions(trajectory["predictions"], positions, stop)
    return collect_contiguous_segments(trajectory, config, stop, references, rejected)
