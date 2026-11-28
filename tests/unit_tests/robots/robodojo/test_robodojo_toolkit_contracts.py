# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证RoboDojo 工具集合、提示词、状态与策略执行。

RoboDojo toolkit registration, observations and policy result delivery."""

import json
import pytest


def report(result):
    return result.data.get("log", {}).get("result", result.data)


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
def test_backend_alone_exposes_policy_primitives_geometry_and_memory(policy_toolkit, backend):
    from environments.simulation.robodojo.planner_prompts.build_planner_prompts import system_prompt, user_prompt
    from harnessvla.planner_prompts.format_prompt_sections import format_prompt

    environment, policy, toolkit = policy_toolkit(backend=backend)
    policy_tool = "awomo05_act" if backend == "awomo05" else "vpp2_act"
    variables = {
        "vla_backend": backend,
        "task": "stack_blocks",
        "seed": 0,
        "layout": 0,
        "env_cfg_type": "arx_x5",
        "output_dir": str(toolkit.state._output_dir),
        "task_summary": "Visible blocks",
        "recipe_tag": "stack_blocks",
        "reference_tag": "stack_blocks_s0_l0",
        "memory_dir": str(toolkit.memory.root),
    }
    prompt = format_prompt(system_prompt(variables), variables=variables)
    prompt += format_prompt(user_prompt(variables), variables=variables)
    expected = {
        "view_env_state",
        "render",
        "finish",
        policy_tool,
        "move_to",
        "rotate_wrist",
        "set_gripper",
        "release",
        "back_project",
        "segment",
        "sample_world_xyz",
        "query_world_map",
        "read_text_file",
        "list_dir",
    }
    assert expected <= set(toolkit._tools)
    other_policy = "vpp2_act" if backend == "awomo05" else "awomo05_act"
    assert other_policy not in toolkit._tools
    assert other_policy not in prompt
    for name in (policy_tool, "move_to", "sample_world_xyz"):
        assert name in prompt
    assert "{{" not in prompt
    assert all("world_xyz" in fields for fields in toolkit.state.get().state["artifacts"].values())
    assert len(toolkit.execute_tool("view_env_state", {}).images) == 3
    assert environment.frame == 0
    assert policy.events == ([("reset",), ("observe", 0)] if backend == "awomo05" else [])
    assert "segment" in prompt


@pytest.mark.parametrize("backend,horizon", [("vpp2", 24), ("awomo05", 8)])
@pytest.mark.parametrize("missing", ["capture", "saved_file"])
def test_partial_rgb_delivery_is_independent_of_policy_history(policy_toolkit, monkeypatch, backend, horizon, missing):
    environment, policy, toolkit = policy_toolkit(limit=100, backend=backend)
    before = list(policy.events)
    if missing == "capture":
        observe = environment.get_obs

        def partial_observation():
            observation = observe()
            observation["vision"]["cam_head"].pop("color")
            return observation

        with monkeypatch.context() as patch:
            patch.setattr(environment, "get_obs", partial_observation)
            tool_result = toolkit.execute_tool("render", {})
        assert "cam_head.png" not in toolkit.state.get().artifacts
    else:
        toolkit.state.artifact_path("cam_head.png").unlink()
        tool_result = toolkit.execute_tool("view_env_state", {})
    assert not tool_result.is_error
    assert len(tool_result.images) == 2
    assert tool_result.data["step"] == toolkit.state.latest_step
    assert tool_result.data["state"]["cameras"]["cam_left_wrist"]["shape"] == [2, 2, 3]
    assert environment.frame == 0 and policy.events == before
    arguments = {"instruction": "stack blocks"} if backend == "vpp2" else {}
    executed = toolkit.execute_tool(f"{backend}_act", arguments)
    assert not executed.is_error
    assert report(executed)["executed_steps"] == environment.frame == horizon


@pytest.mark.parametrize("backend,horizon", [("vpp2", 24), ("awomo05", 8)])
@pytest.mark.parametrize("stop", ["budget", "cancel", "uncertain", "reject"])
def test_policy_backends_share_partial_progress_and_error_feedback(policy_toolkit, monkeypatch, backend, horizon, stop):
    from harnessvla.tools.schedule_planner_tools import ToolCancelled

    environment, policy, toolkit = policy_toolkit(limit=3 if stop == "budget" else 100, backend=backend)
    action = environment._native_step

    def execute(*args, **kwargs):
        if stop == "reject" and environment.frame == 3:
            return (
                environment.get_obs(),
                0.0,
                False,
                {
                    "status": environment.get_status(),
                    "step_before": 3,
                    "step_after": 3,
                    "executed_actions": 0,
                    "terminated": False,
                    "truncated": False,
                    "rejection": "target rejected",
                },
            )
        result = action(*args, **kwargs)
        if stop == "uncertain" and environment.frame == 4:
            raise TimeoutError("reply lost after action")
        return result

    def cancelled():
        if stop == "cancel" and environment.frame == 3:
            raise ToolCancelled("cancelled after three actions")

    monkeypatch.setattr(environment, "_native_step", execute)
    monkeypatch.setattr(toolkit._primitives, "_check_cancelled", cancelled)
    name = f"{backend}_act"
    arguments = {"chunks": 2, **({"instruction": "stack blocks"} if backend == "vpp2" else {})}
    result = toolkit.execute_tool(name, arguments)
    receipt = report(result)
    assert receipt["requested_chunks"] == 2
    assert receipt["executed_chunks"] == 0
    assert receipt["requested_steps"] == 2 * horizon
    assert receipt["executed_steps"] == receipt["executed_actions"] == 3
    assert not receipt["completed"]
    assert receipt["episode_status"] == {"step": 3, "step_limit": environment.limit, "remaining_steps": environment.limit - 3}
    assert receipt["stop_reason"] == {"budget": "budget_exhausted", "cancel": "cancelled", "uncertain": "execution_unknown", "reject": "rejected"}[stop]
    assert result.is_error is (stop != "budget")
    assert "execution" not in result.data and "diagnostics" not in receipt
    if stop == "cancel":
        assert receipt["code"] == "tool_cancelled" and receipt["interrupted"]
    if stop == "uncertain":
        assert receipt["execution_uncertain"]
        assert environment.frame == 4
        toolkit.resume_calls()
        assert toolkit.execute_tool(name, arguments).is_error
        assert environment.frame == 4
    assert len([event for event in policy.events if event[0] == "infer"]) == 1


@pytest.mark.parametrize("backend,horizon", [("vpp2", 24), ("awomo05", 8)])
@pytest.mark.parametrize("completed_chunks", [0, 1])
def test_status_failure_before_chunk_preserves_confirmed_progress(policy_toolkit, monkeypatch, backend, horizon, completed_chunks):
    environment, policy, toolkit = policy_toolkit(limit=100, backend=backend)
    method = "infer" if backend == "vpp2" else "get_action"
    infer = getattr(policy, method)
    get_status = environment.get_status

    def fail_once():
        monkeypatch.setattr(environment, "get_status", get_status)
        raise TimeoutError("status unavailable before chunk")

    def infer_then_fail(*args):
        actions = infer(*args)
        if environment.frame == completed_chunks * horizon:
            monkeypatch.setattr(environment, "get_status", fail_once)
        return actions

    monkeypatch.setattr(policy, method, infer_then_fail)
    tool_result = toolkit.execute_tool(f"{backend}_act", {"chunks": 3, **({"instruction": "stack blocks"} if backend == "vpp2" else {})})
    receipt = report(tool_result)
    assert tool_result.is_error
    assert not receipt["success"] and not receipt["completed"]
    assert receipt["stop_reason"] == "runtime_failure"
    assert receipt["error"] == "status unavailable before chunk"
    assert receipt["requested_chunks"] == 3
    assert receipt["requested_steps"] == receipt["requested_actions"] == 3 * horizon
    assert receipt["executed_chunks"] == completed_chunks
    assert receipt["executed_steps"] == receipt["executed_actions"] == environment.frame == completed_chunks * horizon
    assert receipt["episode_status"]["step"] == environment.frame
    assert toolkit.state.get().result["executed_steps"] == environment.frame
    assert [event for event in policy.events if event[0] == "infer"] == [("infer", i * horizon) for i in range(completed_chunks + 1)]


@pytest.mark.parametrize("backend,horizon", [("vpp2", 24), ("awomo05", 8)])
def test_capture_failure_does_not_invalidate_either_model_history(policy_toolkit, monkeypatch, backend, horizon):
    environment, policy, toolkit = policy_toolkit(limit=100, backend=backend)
    name = f"{backend}_act"
    arguments = {"instruction": "stack blocks"} if backend == "vpp2" else {}

    def fail(*args, **kwargs):
        raise OSError("presentation unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(toolkit, "get_env_state", fail)
        tool_result = toolkit.execute_tool(name, arguments)
        assert tool_result.is_error and report(tool_result)["executed_steps"] == horizon
    assert not toolkit.execute_tool("set_gripper", {"arm": "left", "val": 0.5, "steps": 1}).is_error
    assert not toolkit.execute_tool(name, arguments).is_error
    assert environment.frame == 2 * horizon + 1
    assert [e for e in policy.events if e[0] == "infer"] == [("infer", 0), ("infer", horizon + 1)]
    if backend == "awomo05":
        assert policy.events.count(("reset",)) == 1
        assert [e[1] for e in policy.events if e[0] == "observe"] == list(range(environment.frame + 1))
    else:
        assert environment._history_step == environment.frame


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
def test_environment_only_toolkit_keeps_motion_and_observation_tools(policy_toolkit, backend):
    environment, policy, toolkit = policy_toolkit(backend=backend, vla_client=None)
    assert not {"vpp2_act", "awomo05_act"} & toolkit._tools.keys()
    assert environment._execution.policy_observer is None
    assert not toolkit.execute_tool("view_env_state", {}).is_error
    tool_result = toolkit.execute_tool("set_gripper", {"arm": "left", "val": 0.5, "steps": 1})
    assert not tool_result.is_error
    assert environment.frame == 1
    with pytest.raises(RuntimeError, match="not connected"):
        getattr(toolkit._primitives, f"{backend}_act")(**({"instruction": "stack blocks"} if backend == "vpp2" else {}))
    toolkit.close()
    assert policy.events == []


def test_default_prompt_preserves_vpp2_capabilities():
    from environments.simulation.robodojo.planner_prompts.build_planner_prompts import system_prompt
    from harnessvla.planner_prompts.format_prompt_sections import format_prompt

    prompt = format_prompt(
        system_prompt(),
        variables={
            "output_dir": "output",
            "recipe_tag": "result",
            "reference_tag": "stack_blocks_s0_l0",
            "env_cfg_type": "arx_x5",
            "task": "stack_blocks",
            "memory_dir": "memory",
        },
    )
    for tool in ("vpp2_act", "move_to", "segment", "back_project"):
        assert tool in prompt
    assert "awomo05_act" not in prompt


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
@pytest.mark.parametrize("native_success", [False, True])
def test_finish_uses_native_verdict(policy_toolkit, monkeypatch, backend, native_success):
    environment, policy, toolkit = policy_toolkit(backend)
    status = environment.get_status()
    monkeypatch.setattr(environment, "get_status", lambda: {**status, "success": native_success})
    tool_result = toolkit.execute_tool("finish", {"status": "success", "summary": "Observed outcome"})
    assert tool_result.data["_finish"] and tool_result.data["requested_success"]
    assert tool_result.data["success"] is native_success
    assert tool_result.data["status"] == ("success" if native_success else "failure")
    toolkit.close()
    assert not environment.closed
    if backend == "awomo05":
        assert policy.events.count(("end",)) == 1


@pytest.mark.parametrize("backend,horizon", [("vpp2", 24), ("awomo05", 8)])
def test_policy_result_is_saved_once_and_read_without_mutation(policy_toolkit, backend, horizon):
    from copy import deepcopy

    environment, policy, toolkit = policy_toolkit(backend)
    arguments = {"instruction": "stack blocks"} if backend == "vpp2" else {}
    result = toolkit.execute_tool(f"{backend}_act", arguments)
    assert not result.is_error and len(result.images) == 3
    receipt = deepcopy(report(result))
    assert receipt["executed_steps"] == horizon
    assert toolkit.state.latest_step == 1
    manifest_path = toolkit.state._output_dir / "states.json"
    saved = manifest_path.read_text()
    assert json.loads(saved)["steps"][-1]["result"] == toolkit.state.get().result == receipt
    before = list(policy.events)
    viewed = toolkit.execute_tool("view_env_state", {"step": 1})
    assert report(viewed) == receipt and viewed.images == result.images
    report(viewed)["executed_chunks"] = -1
    assert toolkit.state.get().result == receipt
    assert manifest_path.read_text() == saved
    assert environment.frame == horizon and policy.events == before


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
def test_invalid_policy_budget_does_not_execute(policy_toolkit, backend):
    environment, policy, toolkit = policy_toolkit(backend)
    before = list(policy.events)
    for chunks in (0, -1, 1.5):
        arguments = {"chunks": chunks, **({"instruction": "stack blocks"} if backend == "vpp2" else {})}
        assert toolkit.execute_tool(f"{backend}_act", arguments).is_error
        assert environment.frame == 0 and policy.events == before


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
def test_runtime_reused_after_toolkit_closes(policy_toolkit, tmp_path, backend):
    from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit
    from harnessvla.dashboard.dashboard_events import NullDashboardEventSink

    environment, policy, first = policy_toolkit(backend)
    first.close()
    first.close()
    environment.reset()
    second = RoboDojoToolkit(
        primitives_kwargs={"env": environment, "vla_client": policy, "vla_backend": backend},
        dashboard_events=NullDashboardEventSink(),
        memory=first.memory,
        state_output_dir=tmp_path / "second",
    )
    try:
        tool_result = second.execute_tool(f"{backend}_act", {"instruction": "stack blocks"} if backend == "vpp2" else {})
        assert not tool_result.is_error and report(tool_result)["executed_chunks"] == 1
    finally:
        second.close()
    assert not environment.closed
    if backend == "awomo05":
        assert policy.events.count(("end",)) == 2


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
@pytest.mark.parametrize("untrusted", [False, True])
def test_exploration_restarts_runtime_after_session_cleanup(policy_toolkit, tmp_path, backend, untrusted):
    from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit
    from harnessvla.dashboard.dashboard_events import NullDashboardEventSink

    environment, policy, first = policy_toolkit(backend, mode="exploration")
    arguments = {"instruction": "stack blocks"} if backend == "vpp2" else {}
    assert not first.execute_tool(f"{backend}_act", arguments).is_error
    first.cancel_active_and_wait()
    if untrusted:
        environment.invalidate_execution()
    first.close()
    policy.events.clear()

    second = RoboDojoToolkit(
        primitives_kwargs={"env": environment, "vla_client": policy, "vla_backend": backend},
        dashboard_events=NullDashboardEventSink(),
        memory=first.memory,
        mode="exploration",
        state_output_dir=tmp_path / "second",
    )
    try:
        assert environment.frame == 0
        if backend == "awomo05":
            assert policy.events == [("reset",), ("observe", 0)]
        tool_result = second.execute_tool(f"{backend}_act", arguments)
        assert not tool_result.is_error and report(tool_result)["executed_chunks"] == 1
    finally:
        second.close()
    assert not environment.closed


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
def test_toolkit_startup_failure_releases_execution(policy_toolkit, monkeypatch, backend):
    from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit

    closed = []

    def fail(kit, record):
        closed.append(kit._primitives)
        raise ValueError("initial publication failed")

    monkeypatch.setattr(RoboDojoToolkit, "_publish_step", fail)
    with pytest.raises(ValueError, match="initial publication failed"):
        policy_toolkit(backend)
    primitive = closed[0]
    assert not primitive.env.closed
    assert primitive.env._execution.policy_observer is None
    if backend == "awomo05":
        assert primitive.vla_client.events.count(("end",)) == 1


@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
def test_exploration_policy_reset_recipe_and_finish(policy_toolkit, monkeypatch, backend):
    from pathlib import Path

    environment, policy, toolkit = policy_toolkit(backend, mode="exploration", done_at=2)
    if backend == "awomo05":
        assert policy.events == [("reset",), ("observe", 0)]
    status = environment.get_status
    monkeypatch.setattr(environment, "get_status", lambda: {**status(), "success": environment.is_success()})
    tool = f"{backend}_act"
    arguments = {"instruction": "stack blocks"} if backend == "vpp2" else {}
    assert not toolkit.execute_tool("set_gripper", {"arm": "left", "val": 0.5, "steps": 1}).is_error
    refused = toolkit.execute_tool("finish", {"status": "failure", "summary": "retry"})
    assert not refused.data.get("_finish")
    assert not toolkit.execute_tool("reset", {}).is_error
    assert environment.frame == 0
    assert not toolkit.execute_tool(tool, {"chunks": 1, **arguments}).is_error
    tool_result = toolkit.execute_tool("finish", {"status": "success", "summary": "done"})
    assert tool_result.data["_finish"]
    recipe = [json.loads(line) for line in Path(toolkit.write_recipe("policy")).read_text().splitlines()]
    assert recipe == [{"action": tool, "chunks": 1, **arguments}]
    if backend == "awomo05":
        assert policy.events[-1] == ("end",)
    assert not environment.closed
