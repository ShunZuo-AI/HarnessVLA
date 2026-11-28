# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""维护本次会话的 EnvState、步骤记录以及图像、深度、数组等文件产物。"""

from __future__ import annotations
import base64
import copy
import json
import math
import os
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import IO, Any, Literal
from uuid import uuid4
import imageio.v2 as imageio
import numpy as np
from harnessvla.session.session_record_types import (
    ActionRecord,
    ArtifactRef,
    DataRef,
    MissingInfo,
    ObservationRecord,
    Payload,
    PlannerRecord,
    PredictionRecord,
    TaskRecord,
    ToolCallRecord,
)
from harnessvla.utils.run_logging import get_logger

logger = get_logger("env_state")

manifest_name = "states.json"
image_suffixes = {".png", ".jpg", ".jpeg"}
text_suffixes = {".txt", ".md"}
supported_suffixes = image_suffixes | {".npy", ".npz", ".json", ".jsonl", ".mp4", ".bin"} | text_suffixes


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


@dataclass
class StepRecord:
    """记录单步动作状态及产物名称。"""

    step_idx: int
    state: dict[str, Any]
    terminated: bool = False
    truncated: bool = False
    artifacts: set[str] = field(default_factory=set)
    command: dict | None = None
    result: dict | None = None
    elapsed_s: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_blob(self) -> dict[str, Any]:
        blob: dict[str, Any] = {
            "step_idx": self.step_idx,
            "state": self.state,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "artifacts": sorted(self.artifacts),
        }
        if self.command is not None:
            blob["command"] = self.command
        if self.result is not None:
            blob["result"] = self.result
        if self.elapsed_s is not None:
            blob["elapsed_s"] = self.elapsed_s
        if self.extras:
            blob["extras"] = self.extras
        return blob


class EnvState:
    """管理任务记录、工具步骤和运行产物。"""

    def __init__(self, output_dir: Path | str):
        self._output_dir = Path(output_dir)
        self._artifact_lock = threading.Lock()
        self._records_lock = threading.Lock()
        self._task: TaskRecord | None = None
        self._planners: dict[str, PlannerRecord] = {}
        self._tool_calls: dict[str, ToolCallRecord] = {}
        self._observations: dict[str, ObservationRecord] = {}
        self._actions: dict[str, ActionRecord] = {}
        self._predictions: dict[str, PredictionRecord] = {}
        self._id_counters = dict.fromkeys(("P", "T", "O", "A", "V"), 0)
        self.reset()

    @staticmethod
    def _validate_name(name: str) -> str:
        if not isinstance(name, str) or not name:
            raise ValueError("artifact name must be a non-empty string")
        path = Path(name)
        if path.name != name or path.is_absolute() or name in {".", ".."}:
            raise ValueError(f"artifact name must be a base filename: {name!r}")
        if name == manifest_name:
            raise ValueError(f"{manifest_name!r} is reserved")
        if path.suffix.lower() not in supported_suffixes:
            raise ValueError(f"unsupported artifact suffix: {path.suffix or '<none>'}")
        return name

    def get_artifact_path(self, name: str, step: int | None) -> Path:
        name = self._validate_name(name)
        if step is None:
            return self._output_dir / name
        if step < 0:
            raise ValueError("artifact writes require a nonnegative step")
        artifact = Path(name)
        return self._output_dir / name / f"{step:02d}{artifact.suffix}"

    def get_manifest_path(self) -> Path:
        return self._output_dir / manifest_name

    def get_temporary_path(self, destination: Path) -> Path:
        return destination.with_name(f".{destination.stem}.tmp{destination.suffix}")

    def get_step_record(self, step: int) -> StepRecord:
        """返回可原地更新的指定步骤记录。"""
        if 0 <= step < len(self._steps):
            return self._steps[step]
        raise KeyError(f"step {step} not present in state trace")

    def write_state_manifest(self) -> None:
        destination = self.get_manifest_path()
        temporary = self.get_temporary_path(destination)
        manifest = {"run_artifacts": sorted(self._run_artifacts), "steps": [record.to_blob() for record in self._steps]}
        try:
            with temporary.open("w") as file_handle:
                json.dump(manifest, file_handle, indent=2, default=json_default)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def start_task(self, *, instruction: str, config: Payload) -> str:
        """启动任务并返回标识；新任务须使用新的状态容器。"""
        with self._records_lock:
            if self._task is not None:
                raise RuntimeError("a task has already been started")
            self._task = TaskRecord(
                task_id=uuid4().hex, instruction=instruction, config=copy.deepcopy(config), status="running", started_at=datetime.now(timezone.utc)
            )
            return self._task.task_id

    def end_task(self, *, status: Literal["completed", "failed", "cancelled"], stop_reason: str, result: Payload | None = None) -> None:
        """执行和采集全部结束后记录任务完成。"""
        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError(f"invalid task end status: {status!r}")
        with self._records_lock:
            task = self.get_active_task()
            result = copy.deepcopy(result)
            task.status = status
            task.stop_reason = stop_reason
            task.result = result
            task.ended_at = datetime.now(timezone.utc)

    def get_task(self) -> TaskRecord | None:
        """返回任务快照，尚未启动时返回 None。"""
        with self._records_lock:
            return copy.deepcopy(self._task)

    def get_active_task(self) -> TaskRecord:
        if self._task is None or self._task.status != "running":
            raise RuntimeError("task is not running")
        return self._task

    def create_record_id(self, kind: Literal["P", "T", "O", "A", "V"]) -> str:
        """在记录锁内分配新标识。"""
        self._id_counters[kind] += 1
        return f"{kind}{self._id_counters[kind]}"

    def register_planner(
        self,
        *,
        backend: str,
        status: Literal["open", "completed", "failed", "cancelled"] = "open",
        request: Payload | None = None,
        response: Payload | None = None,
        source_ids: dict[str, str] | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """登记模型调用，工具调用另行登记。"""
        with self._records_lock:
            self.get_active_task()
            record = copy.deepcopy(
                PlannerRecord(
                    planner_id=self.create_record_id("P"),
                    backend=backend,
                    status=status,
                    request=request,
                    response=response,
                    source_ids=source_ids or {},
                    started_at=started_at,
                    ended_at=ended_at,
                    missing=missing or {},
                )
            )
            self._planners[record.planner_id] = record
            return record.planner_id

    def register_tool_call(
        self,
        *,
        planner_id: str | None,
        name: str,
        arguments: Payload,
        origin: Literal["model", "program", "unknown"] = "model",
        status: Literal["requested", "running", "completed", "failed", "cancelled", "not_executed", "unknown"] = "requested",
        source_ids: dict[str, str] | None = None,
        effective_instruction: str | None = None,
        model_config: Payload | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        raw_result: Payload | None = None,
        feedback: Payload | None = None,
        before_observation_id: str | None = None,
        after_observation_id: str | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """登记工具调用，可关联模型响应。"""
        with self._records_lock:
            self.get_active_task()
            planner = self._planners[planner_id] if planner_id is not None else None
            record = copy.deepcopy(
                ToolCallRecord(
                    tool_call_id=self.create_record_id("T"),
                    planner_id=planner_id,
                    origin=origin,
                    name=name,
                    arguments=arguments,
                    status=status,
                    source_ids=source_ids or {},
                    effective_instruction=effective_instruction,
                    model_config=model_config,
                    started_at=started_at,
                    ended_at=ended_at,
                    raw_result=raw_result,
                    feedback=feedback,
                    before_observation_id=before_observation_id,
                    after_observation_id=after_observation_id,
                    missing=missing or {},
                )
            )
            if planner is not None:
                planner.tool_calls.append(record)
            self._tool_calls[record.tool_call_id] = record
            return record.tool_call_id

    def register_observation(self, *, payload: Payload, captured_at: datetime | None = None, missing: dict[str, MissingInfo] | None = None) -> str:
        """按采集顺序登记观测，复用标识可共享内容。"""
        with self._records_lock:
            self.get_active_task()
            record = copy.deepcopy(
                ObservationRecord(observation_id=self.create_record_id("O"), payload=payload, captured_at=captured_at, missing=missing or {})
            )
            self._observations[record.observation_id] = record
            return record.observation_id

    def register_action(
        self,
        *,
        tool_call_id: str,
        source: Literal["vla", "tool_computed", "direct"],
        action: Payload,
        before_observation_id: str | None,
        after_observation_id: str | None,
        executed_at: datetime | None = None,
        result: Payload | None = None,
        prediction_id: str | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """登记已确认动作，并按需关联 VLA 预测。"""
        with self._records_lock:
            self.get_active_task()
            if tool_call_id not in self._tool_calls:
                raise KeyError(tool_call_id)
            prediction = self._predictions[prediction_id] if prediction_id is not None else None
            if prediction is not None and (source != "vla" or prediction.tool_call_id != tool_call_id):
                raise ValueError("prediction requires a VLA action from the same tool call")
            record = copy.deepcopy(
                ActionRecord(
                    action_id=self.create_record_id("A"),
                    tool_call_id=tool_call_id,
                    source=source,
                    action=action,
                    before_observation_id=before_observation_id,
                    after_observation_id=after_observation_id,
                    executed_at=executed_at,
                    result=result,
                    missing=missing or {},
                )
            )
            self._actions[record.action_id] = record
            if prediction is not None:
                prediction.action_ids.append(record.action_id)
            return record.action_id

    def register_prediction(
        self, *, tool_call_id: str, instruction: str, action_ids: list[str] | None = None, missing: dict[str, MissingInfo] | None = None
    ) -> str:
        """登记 VLA 预测，可关联已执行动作。"""
        with self._records_lock:
            self.get_active_task()
            tool_call = self._tool_calls[tool_call_id]
            action_ids = action_ids or []
            for action_id in action_ids:
                if self._actions[action_id].tool_call_id != tool_call_id:
                    raise ValueError(f"action {action_id!r} does not belong to tool call {tool_call_id!r}")
            record = copy.deepcopy(
                PredictionRecord(
                    prediction_id=self.create_record_id("V"),
                    planner_id=tool_call.planner_id,
                    tool_call_id=tool_call_id,
                    instruction=instruction,
                    action_ids=action_ids,
                    missing=missing or {},
                )
            )
            self._predictions[record.prediction_id] = record
            return record.prediction_id

    def update_planner(
        self,
        planner_id: str,
        *,
        status: Literal["open", "completed", "failed", "cancelled"] | None = None,
        response: Payload | None = None,
        source_ids: dict[str, str] | None = None,
        ended_at: datetime | None = None,
        missing: dict[str, MissingInfo | None] | None = None,
    ) -> None:
        """更新运行中的模型调用，None 保留原字段值。"""
        with self._records_lock:
            self.get_active_task()
            record = self._planners[planner_id]
            if status is not None and status not in {"open", "completed", "failed", "cancelled"}:
                raise ValueError(f"invalid planner status: {status!r}")
            self.update_tool_call_record(record, values={"status": status, "response": response, "ended_at": ended_at}, source_ids=source_ids, missing=missing)

    def update_tool_call(
        self,
        tool_call_id: str,
        *,
        planner_id: str | None = None,
        response_tool_index: int | None = None,
        unlink_planner: bool = False,
        origin: Literal["model", "program", "unknown"] | None = None,
        status: Literal["requested", "running", "completed", "failed", "cancelled", "not_executed", "unknown"] | None = None,
        effective_instruction: str | None = None,
        model_config: Payload | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        raw_result: Payload | None = None,
        feedback: Payload | None = None,
        before_observation_id: str | None = None,
        after_observation_id: str | None = None,
        source_ids: dict[str, str] | None = None,
        missing: dict[str, MissingInfo | None] | None = None,
    ) -> None:
        """更新运行中的工具调用。"""
        with self._records_lock:
            self.get_active_task()
            record = self._tool_calls[tool_call_id]
            if status is not None and status not in {"requested", "running", "completed", "failed", "cancelled", "not_executed", "unknown"}:
                raise ValueError(f"invalid tool call status: {status!r}")
            planner = None
            if unlink_planner and planner_id is not None:
                raise ValueError("cannot link and unlink a tool call in the same update")
            if planner_id is not None:
                if record.planner_id is not None and record.planner_id != planner_id:
                    raise ValueError(f"tool call {tool_call_id!r} already belongs to planner {record.planner_id!r}")
                if record.planner_id is None:
                    planner = self._planners[planner_id]
            self.update_tool_call_record(
                record,
                values={
                    "origin": origin,
                    "status": status,
                    "effective_instruction": effective_instruction,
                    "model_config": model_config,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "raw_result": raw_result,
                    "feedback": feedback,
                    "before_observation_id": before_observation_id,
                    "after_observation_id": after_observation_id,
                },
                source_ids=source_ids,
                missing=missing,
            )
            if unlink_planner and record.planner_id is not None:
                self._planners[record.planner_id].tool_calls.remove(record)
                record.planner_id = None
            elif planner is not None:
                record.planner_id = planner.planner_id
                if response_tool_index is None:
                    planner.tool_calls.append(record)
                else:
                    planner.tool_calls.insert(response_tool_index, record)
            if planner is not None or unlink_planner:
                for prediction in self._predictions.values():
                    if prediction.tool_call_id == tool_call_id:
                        prediction.planner_id = record.planner_id
            for name in ("before_observation_id", "after_observation_id"):
                if missing and missing.get(name) is not None:
                    setattr(record, name, None)

    @staticmethod
    def update_tool_call_record(
        record: PlannerRecord | ToolCallRecord, *, values: dict[str, Any], source_ids: dict[str, str] | None, missing: dict[str, MissingInfo | None] | None
    ) -> None:
        """在记录锁内原地更新调用记录。"""
        values = {name: value for name, value in values.items() if value is not None}
        for name in ("response", "model_config", "raw_result", "feedback"):
            if name in values and getattr(record, name) is not None:
                raise ValueError(f"{name} has already been captured")
        values, source_ids, missing = copy.deepcopy((values, source_ids or {}, missing or {}))
        for name, value in values.items():
            setattr(record, name, value)
        record.source_ids.update(source_ids)
        for name, reason in missing.items():
            if reason is None:
                record.missing.pop(name, None)
            else:
                record.missing[name] = reason

    def get_planner(self, planner_id: str) -> PlannerRecord:
        """返回模型调用及其工具调用快照。"""
        with self._records_lock:
            return copy.deepcopy(self._planners[planner_id])

    def get_tool_call(self, tool_call_id: str) -> ToolCallRecord:
        """按标识读取工具调用快照。"""
        with self._records_lock:
            return copy.deepcopy(self._tool_calls[tool_call_id])

    def get_observation(self, observation_id: str) -> ObservationRecord:
        """按标识读取观测快照。"""
        with self._records_lock:
            return copy.deepcopy(self._observations[observation_id])

    def get_action(self, action_id: str) -> ActionRecord:
        """按标识读取已执行动作快照。"""
        with self._records_lock:
            return copy.deepcopy(self._actions[action_id])

    def planner_records(self) -> list[PlannerRecord]:
        """按登记顺序返回模型调用快照。"""
        with self._records_lock:
            return copy.deepcopy(list(self._planners.values()))

    def tool_call_records(self) -> list[ToolCallRecord]:
        """按登记顺序返回全部工具调用快照。"""
        with self._records_lock:
            return copy.deepcopy(list(self._tool_calls.values()))

    def action_records(self) -> list[ActionRecord]:
        """按登记顺序返回已执行动作快照。"""
        with self._records_lock:
            return copy.deepcopy(list(self._actions.values()))

    def prediction_records(self) -> list[PredictionRecord]:
        """按登记顺序返回 VLA 预测快照。"""
        with self._records_lock:
            return copy.deepcopy(list(self._predictions.values()))

    @property
    def trajectory_dir(self) -> Path:
        """返回当前任务的轨迹目录。"""
        if self._task is None:
            raise RuntimeError("start_task() must run before accessing trajectory_dir")
        return self._output_dir / "trajectories" / self._task.task_id

    def save_trajectory_artifact(self, value: np.ndarray | bytes, *, name: str | None = None) -> ArtifactRef:
        """保存数组或字节附件并返回引用。"""
        root = self.trajectory_dir
        if not isinstance(value, (np.ndarray, bytes)):
            raise TypeError("trajectory artifacts must be numpy arrays or bytes")
        is_bytes = isinstance(value, bytes)
        suffix = ".bin" if is_bytes else ".npy"
        name = self._validate_name(name if name is not None else f"capture-{uuid4().hex}{suffix}")
        if Path(name).suffix != suffix:
            raise ValueError(f"trajectory artifact name must end with {suffix}")
        path = f"artifacts/{name}"
        destination = root / path
        with self._artifact_lock:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with self.write_trajectory_record(destination, binary=True) as file:
                if is_bytes:
                    file.write(value)
                else:
                    np.save(file, value, allow_pickle=False)
        return ArtifactRef(
            path=path, kind="bytes" if is_bytes else "ndarray", dtype=None if is_bytes else str(value.dtype), shape=None if is_bytes else value.shape
        )

    def save_planner_trajectory(self) -> Path:
        """任务结束后保存模型、动作和预测记录。"""
        if self._task is None or self._task.status == "running":
            raise RuntimeError("end_task() must finish before saving the trajectory")
        root = self.trajectory_dir
        (root / "artifacts").mkdir(parents=True, exist_ok=True)
        unlinked_tool_calls = [call for call in self._tool_calls.values() if call.planner_id is None]
        encoder = TrajectoryEncoder(self)
        encoder.reserve_artifacts(self._task)
        for planner in self._planners.values():
            encoder.reserve_artifacts(planner)
        encoder.reserve_artifacts(unlinked_tool_calls)
        for observation in self._observations.values():
            encoder.reserve_artifacts(observation)
        for action in self._actions.values():
            encoder.reserve_artifacts(action)
        for prediction in self._predictions.values():
            encoder.reserve_artifacts(prediction)

        with self.write_trajectory_record(root / "planners.jsonl") as file:
            for planner in self._planners.values():
                json.dump(encoder.encode(planner), file, ensure_ascii=False, allow_nan=False)
                file.write("\n")
        observations: dict[str, Any] = {}
        record_files = [("actions.jsonl", self._actions.values(), ("before", "after")), ("predictions.jsonl", self._predictions.values(), ())]
        if unlinked_tool_calls:
            record_files.append(("unlinked_tool_calls.jsonl", unlinked_tool_calls, ()))
        for filename, records, sides in record_files:
            with self.write_trajectory_record(root / filename) as file:
                for record in records:
                    data = encoder.encode(record)
                    for side in sides:
                        observation_id = getattr(record, f"{side}_observation_id")
                        if observation_id is not None and observation_id not in observations:
                            observations[observation_id] = encoder.encode(self._observations[observation_id])
                        data[f"{side}_observation"] = observations[observation_id] if observation_id is not None else None
                    json.dump(data, file, ensure_ascii=False, allow_nan=False)
                    file.write("\n")
        with self.write_trajectory_record(root / "task.json") as file:
            json.dump({"schema_version": 5, "task": encoder.encode(self._task)}, file, ensure_ascii=False, allow_nan=False, indent=2)
        return root

    @contextmanager
    def write_trajectory_record(self, destination: Path, *, binary: bool = False) -> Generator[IO[Any], None, None]:
        """轨迹文件写入成功后再替换目标文件。"""
        temporary = self.get_temporary_path(destination)
        try:
            with temporary.open("wb" if binary else "w", encoding=None if binary else "utf-8") as file:
                yield file
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def reset(self) -> None:
        """清空旧工具状态，保留任务记录和磁盘产物。"""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._steps: list[StepRecord] = []
        self._run_artifacts: set[str] = set()
        self._step_open = False

    @property
    def latest_step(self) -> int | None:
        if not self._steps:
            return None
        return self._steps[-1].step_idx

    def latest_record(self) -> StepRecord | None:
        """返回最新步骤的原始记录引用。"""
        return self._steps[-1] if self._steps else None

    def resolve_observation_step(self, step: int | None) -> int | None:
        if step is None:
            return None
        if step == -1:
            latest = self.latest_step
            if latest is None:
                raise LookupError("no steps available")
            return latest
        if step < 0:
            raise ValueError("step must be -1, None, or nonnegative")
        return step

    def save(self, name: str, value: Any, *, step: int | None = -1, **options: Any) -> str | None:
        """按产物名称序列化数据并返回文件名。"""
        with self._artifact_lock:
            step = self.resolve_observation_step(step)
            destination = self.get_artifact_path(name, step)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.get_temporary_path(destination)
            suffix = destination.suffix.lower()
            record: StepRecord | None = self.get_step_record(step) if step is not None else None
            try:
                if suffix in image_suffixes:
                    array = np.asarray(value)
                    if array.dtype != np.uint8:
                        array = array.astype(np.uint8)
                    imageio.imwrite(temporary, array)
                elif suffix == ".npy":
                    np.save(temporary, np.asarray(value))
                elif suffix == ".npz":
                    np.savez_compressed(temporary, array=np.asarray(value))
                elif suffix == ".json":
                    with temporary.open("w") as file_handle:
                        json.dump(value, file_handle, indent=2, default=json_default)
                elif suffix == ".jsonl":
                    with temporary.open("w") as file_handle:
                        if isinstance(value, str):
                            file_handle.write(value)
                        else:
                            for item in value:
                                file_handle.write(json.dumps(item, default=json_default) + "\n")
                elif suffix == ".mp4":
                    if isinstance(value, (bytes, bytearray, memoryview)):
                        temporary.write_bytes(bytes(value))
                    else:
                        imageio.mimwrite(temporary, list(value), fps=int(options.get("fps", 20)), codec="libx264")
                elif suffix in text_suffixes:
                    temporary.write_text(str(value))
                elif suffix == ".bin":
                    temporary.write_bytes(bytes(value))
                else:
                    raise ValueError(f"unsupported artifact suffix: {suffix}")
                os.replace(temporary, destination)
                if record is not None:
                    record.artifacts.add(name)
                else:
                    self._run_artifacts.add(name)
                if not self._step_open:
                    self.write_state_manifest()
                return name
            except Exception as exception:
                logger.warning("failed to save artifact %s: %s", name, exception)
                return None
            finally:
                temporary.unlink(missing_ok=True)

    def load(self, name: str, *, step: int | None = -1) -> Any:
        """加载产物，step=-1 表示最新记录步骤。"""
        resolved_step = self.resolve_observation_step(step)
        source = self.get_artifact_path(name, resolved_step)
        suffix = source.suffix.lower()
        if suffix in image_suffixes:
            return imageio.imread(source)
        if suffix == ".npy":
            return np.load(source)
        if suffix == ".npz":
            with np.load(source) as archive:
                return archive["array"]
        if suffix == ".json":
            with source.open() as file_handle:
                return json.load(file_handle)
        if suffix == ".jsonl":
            with source.open() as file_handle:
                return [json.loads(line) for line in file_handle if line.strip()]
        if suffix in text_suffixes:
            return source.read_text()
        return source.read_bytes()

    def load_bytes(self, name: str, *, step: int | None = -1) -> bytes:
        resolved_step = self.resolve_observation_step(step)
        return self.get_artifact_path(name, resolved_step).read_bytes()

    def artifact_path(self, name: str, *, step: int | None = -1) -> Path:
        """返回产物的规范文件系统路径。"""
        resolved_step = self.resolve_observation_step(step)
        return self.get_artifact_path(name, resolved_step)

    def exists(self, name: str, *, step: int | None = -1) -> bool:
        try:
            resolved_step = self.resolve_observation_step(step)
        except LookupError:
            return False
        return self.get_artifact_path(name, resolved_step).exists()

    def prune_artifacts(self, names: tuple[str, ...], *, step: int, keep_last: int) -> None:
        """删除超出保留窗口的指定步骤产物。"""
        old = step - keep_last
        if old < 0:
            return
        for name in names:
            path = self.get_artifact_path(name, old)
            try:
                path.unlink(missing_ok=True)
            except OSError as exception:
                logger.warning("failed to prune artifact %s at step %d: %s", name, old, exception)

    @contextmanager
    def record_step(
        self,
        *,
        state: dict[str, Any],
        terminated: bool = False,
        truncated: bool = False,
        command: dict | None = None,
        result: dict | None = None,
        elapsed_s: float | None = None,
        extras: dict[str, Any] | None = None,
    ) -> Generator[int, None, None]:
        """追加步骤记录并返回索引，后续产物默认绑定该步骤。"""
        if self._step_open:
            raise RuntimeError("a step record is already open")
        record = StepRecord(
            step_idx=len(self._steps),
            state=copy.deepcopy(state),
            terminated=terminated,
            truncated=truncated,
            command=copy.deepcopy(command),
            result=copy.deepcopy(result),
            elapsed_s=elapsed_s,
            extras=copy.deepcopy(extras or {}),
        )
        self._steps.append(record)
        self._step_open = True
        try:
            yield record.step_idx
        except BaseException as e:
            for name in record.artifacts:
                try:
                    self.get_artifact_path(name, record.step_idx).unlink(missing_ok=True)
                except OSError as cleanup_error:
                    logger.warning("failed to remove artifact %s from discarded step %d: %s", name, record.step_idx, cleanup_error)
            if self._steps and self._steps[-1] is record:
                self._steps.pop()
            logger.warning("step %d is discarded due to exception during record: %s", record.step_idx, e)
            if not isinstance(e, Exception):
                raise
            raise RuntimeError(f"failed to record step {record.step_idx}: {e}") from e
        finally:
            self._step_open = False
            self.write_state_manifest()

    def get(self, step: int = -1) -> StepRecord:
        resolved_step = self.resolve_observation_step(step)
        if resolved_step is None:
            raise ValueError(f"step {step} must be -1 or nonnegative")
        with self._artifact_lock:
            return copy.deepcopy(self.get_step_record(resolved_step))

    def records(self) -> list[StepRecord]:
        return copy.deepcopy(self._steps)


class TrajectoryEncoder:
    """序列化轨迹数据，统一管理附件命名、去重和缺失记录。"""

    def __init__(self, state: EnvState) -> None:
        self.state = state
        self.root = state.trajectory_dir
        self.reserved_paths: set[Path] = set()
        self.byte_artifacts: dict[str, ArtifactRef] = {}
        self.attachment_count = 0

    def reserve_artifacts(self, value: Any) -> None:
        """预留已有附件路径，防止新附件覆盖原始文件。"""
        if isinstance(value, ArtifactRef):
            self.reserved_paths.add((self.root / value.path).resolve())
        elif is_dataclass(value):
            for item in fields(value):
                self.reserve_artifacts(getattr(value, item.name))
        elif isinstance(value, dict):
            for item in value.values():
                self.reserve_artifacts(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self.reserve_artifacts(item)

    def encode(
        self,
        value: Any,
        *,
        missing: dict[str, MissingInfo] | None = None,
        pointer: str = "",
        inline_array_paths: tuple[str, ...] = (),
        base64_paths: dict[str, str] | None = None,
    ) -> Any:
        """按数据类型编码记录，数组和字节交给附件处理。"""
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, str) and base64_paths and pointer in base64_paths:
            return self.encode_base64(value, base64_paths[pointer], missing, pointer)
        if isinstance(value, np.ndarray) and pointer in inline_array_paths:
            return {
                "$type": "ndarray",
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "value": self.encode(value.tolist(), missing=missing, pointer=pointer, base64_paths=base64_paths),
            }
        if isinstance(value, (np.ndarray, bytes)):
            return self.encode_attachment(value, missing, pointer)
        if is_dataclass(value):
            return self.encode_record(value)
        if isinstance(value, dict):
            data = {
                key: self.encode(
                    item,
                    missing=missing,
                    pointer=f"{pointer}/{key.replace('~', '~0').replace('/', '~1')}",
                    inline_array_paths=inline_array_paths,
                    base64_paths=base64_paths,
                )
                for key, item in value.items()
            }
            return {"$type": "dict", "value": data} if "$type" in value else data
        if isinstance(value, (list, tuple)):
            return [
                self.encode(item, missing=missing, pointer=f"{pointer}/{index}", inline_array_paths=inline_array_paths, base64_paths=base64_paths)
                for index, item in enumerate(value)
            ]
        if isinstance(value, float) and not math.isfinite(value):
            return {"$type": "float", "value": str(value)}
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, Path):
            return str(value)
        return value

    def encode_base64(self, value: str, base64_prefix: str, missing: dict[str, MissingInfo], pointer: str) -> Any:
        """解码显式标记的 Base64 内容并保存附件。"""
        prefix = base64_prefix
        try:
            if not value.startswith(prefix):
                raise ValueError("Base64 prefix does not match the captured value")
            decoded = base64.b64decode(value[len(prefix) :], validate=True)
        except ValueError as exc:
            missing[pointer] = MissingInfo("capture_failed", f"{type(exc).__name__}: {exc}")
            return None
        reference = self.encode(decoded, missing=missing, pointer=pointer)
        if reference is not None:
            reference["base64_prefix"] = prefix
        return reference

    def encode_attachment(self, value: np.ndarray | bytes, missing: dict[str, MissingInfo] | None, pointer: str) -> Any:
        """为数组和字节分配附件，复用相同字节并记录写入失败。"""
        is_bytes = isinstance(value, bytes)
        digest = sha256(value).hexdigest() if is_bytes else None
        if digest is not None and digest in self.byte_artifacts:
            return self.encode(self.byte_artifacts[digest])
        suffix = ".bin" if is_bytes else ".npy"
        while True:
            self.attachment_count += 1
            path = f"artifacts/payload-{self.attachment_count:06d}{suffix}"
            destination = self.root / path
            if not any(candidate.resolve() in self.reserved_paths for candidate in (destination, self.state.get_temporary_path(destination))):
                break
        try:
            value = self.state.save_trajectory_artifact(value, name=destination.name)
        except OSError as exc:
            if missing is None:
                raise
            missing[pointer] = MissingInfo("capture_failed", f"{type(exc).__name__}: {exc}")
            return None
        if digest is not None:
            self.byte_artifacts[digest] = value
        return self.encode_record(value)

    def encode_record(self, value: Any) -> dict[str, Any]:
        """编码数据类字段，将采集失败标记合入记录。"""
        is_payload = isinstance(value, Payload)
        failures = {} if is_payload else None
        data = {
            item.name: self.encode(
                getattr(value, item.name),
                missing=failures if item.name == "data" else None,
                inline_array_paths=(value.inline_array_paths if is_payload and item.name == "data" else ()),
                base64_paths=(value.base64_paths if is_payload and item.name == "data" else None),
            )
            for item in fields(value)
            if not (is_payload and item.name in {"inline_array_paths", "base64_paths"})
        }
        if failures:
            data["missing"].update(self.encode(failures))
            data["completeness"] = "partial"
        if isinstance(value, (ArtifactRef, DataRef)):
            data["$type"] = "artifact_ref" if isinstance(value, ArtifactRef) else "data_ref"
        return data
