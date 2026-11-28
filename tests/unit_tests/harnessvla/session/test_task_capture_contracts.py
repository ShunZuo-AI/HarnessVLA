# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证任务执行轨迹的采集。

Planner task capture snapshots and outcomes after execution cleanup."""

from __future__ import annotations
import json
import logging
import pytest
from pydantic_core import to_jsonable_python
from harnessvla.environment_runtime import RunConfig
from harnessvla.planner.planner_interface import PlannerResult
from harnessvla.session import EnvState, Payload
from harnessvla.session.planner_capture import end_planner_task, task_config_snapshot
from harnessvla.utils.mcp_servers import McpServerSpec


@pytest.mark.parametrize(
    "exception,cancelled_reason,expected_status,expected_reason",
    [
        (None, None, "failed", "timeout"),
        (KeyboardInterrupt(), None, "cancelled", "operator"),
        (RuntimeError("cleanup failed"), None, "failed", "execution_error"),
        (None, "task_replaced", "cancelled", "task_replaced"),
    ],
)
def test_task_end_keeps_partial_records_and_actual_stop_cause(tmp_path, exception, cancelled_reason, expected_status, expected_reason):
    state = EnvState(tmp_path)
    state.start_task(instruction="Move the cup.", config=Payload("test.config", {}))
    planner_id = state.register_planner(backend="api", status="completed", request=Payload("test", {"messages": ["Move the cup."]}))
    tool_id = state.register_tool_call(planner_id=planner_id, name="move", arguments=Payload("json", {}))
    result = PlannerResult(error="planner timed out", stop_reason="timeout", stats={"turns_used": 1})
    end_planner_task(state, result, finish_result=None, environment_success=False, exception=exception, cancelled_reason=cancelled_reason)
    task = state.get_task()
    assert (task.status, task.stop_reason) == (expected_status, expected_reason)
    assert task.result.data["environment_success"] is False
    assert task.ended_at >= task.started_at
    assert state.get_planner(planner_id).status == "completed"
    root = tmp_path / "trajectories" / task.task_id
    saved_task = json.loads((root / "task.json").read_text())["task"]
    assert (saved_task["status"], saved_task["stop_reason"]) == (expected_status, expected_reason)
    assert saved_task["result"]["data"] == task.result.data
    planner = json.loads((root / "planners.jsonl").read_text())
    assert planner["planner_id"] == planner_id
    assert planner["status"] == "completed"
    assert planner["tool_calls"][0]["tool_call_id"] == tool_id
    assert planner["tool_calls"][0]["status"] == "requested"


@pytest.mark.parametrize(
    ("verdict", "status", "reason"), [("operator_finished", "completed", "operator_finished"), ("operator_aborted", "cancelled", "operator")]
)
def test_operator_verdict_is_separate_from_planner_error(tmp_path, verdict, status, reason):
    state = EnvState(tmp_path)
    state.start_task(instruction="Task", config=Payload("test", {}))
    result = PlannerResult(error="interrupted model", stop_reason="planner_error")
    end_planner_task(state, result, finish_result={verdict: True}, environment_success=True, exception=None)
    task = state.get_task()
    assert task.status == status and task.stop_reason == reason
    assert task.result.data["error"] == "interrupted model"
    root = tmp_path / "trajectories" / task.task_id
    assert json.loads((root / "task.json").read_text())["task"]["status"] == status


def test_save_failure_is_logged_without_replacing_execution_error(tmp_path, monkeypatch, caplog):
    state = EnvState(tmp_path)
    state.start_task(instruction="Task", config=Payload("test", {}))
    monkeypatch.setattr(logging.getLogger("harnessvla"), "propagate", True)

    def fail_save():
        raise OSError("disk full")

    monkeypatch.setattr(state, "save_planner_trajectory", fail_save)
    error = RuntimeError("model failed")
    with pytest.raises(RuntimeError, match="model failed") as caught:
        try:
            raise error
        finally:
            end_planner_task(state, None, finish_result=None, environment_success=None, exception=error)
    assert caught.value is error
    assert state.get_task().status == "failed"
    assert state.get_task().result.data["error"] == "RuntimeError: model failed"
    assert "Failed to save planner trajectory" in caplog.text
    assert "disk full" in caplog.text


def test_task_config_snapshot_redacts_mcp_header_values(tmp_path) -> None:
    spec = McpServerSpec(
        name="facility",
        url="https://facility.example/mcp?token=secret",
        headers={"Authorization": "Bearer secret"},
        tools=("read_power_meter",),
        sync_with_robot=True,
    )
    run_config = RunConfig(recipe_tag="run", output_dir=tmp_path, prompt_vars={}, task_desc={}, mcp_servers=(spec,))

    config = task_config_snapshot({"planner": "api", "shared_mcp_servers": (spec,)}, run_config)

    serialized_snapshot = json.dumps(to_jsonable_python(config))
    assert "Bearer secret" not in serialized_snapshot
    assert "token=secret" not in serialized_snapshot
    redacted = {"Authorization": "<redacted>"}
    assert config["run"]["mcp_servers"][0]["headers"] == redacted
    assert config["arguments"]["shared_mcp_servers"][0]["headers"] == redacted
    assert config["run"]["mcp_servers"][0]["url"] == ("https://facility.example/mcp?<redacted>")
    assert config["run"]["mcp_servers"][0]["tools"] == ("read_power_meter",)
    assert config["run"]["mcp_servers"][0]["sync_with_robot"] is True

    bare = task_config_snapshot({"planner": "api", "shared_mcp_servers": ()}, RunConfig(recipe_tag="run", output_dir=tmp_path, prompt_vars={}, task_desc={}))
    assert "shared_mcp_servers" not in bare["arguments"]
    assert "mcp_servers" not in bare["run"]
