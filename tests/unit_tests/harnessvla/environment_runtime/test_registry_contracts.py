# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证机器人发现与注册。"""

from __future__ import annotations
from argparse import ArgumentParser
from dataclasses import FrozenInstanceError
from pathlib import Path
from string import Formatter
import pytest
from environments.simulation.robotwin.register_robot_environment import env_runtime_contract, model_spec, robotwin_camera_names, vla_runtime_contract
from harnessvla.environment_runtime import enumerate_robots, get_robot_spec
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig

expected_robots = ("dual_franka", "efe", "franka", "libero", "robocasa", "robodojo", "robolab", "robotwin", "yam")

# EFE drives one external episode and offers no task switch or reset.
robots_without_dashboard = ("efe",)

prompt_variables = {
    "yam": {"task_id": 1, "seed": 0, "recipe_tag": "yam_t1_s0", "instruction": "Move the object to the target", "mode": "eval", "memory_dir": "/memory"},
    "libero": {
        "suite": "libero_object_task",
        "task": 2,
        "seed": 3,
        "recipe_tag": "object_task_t2_s3",
        "mode": "eval",
        "memory_profile": "hf",
        "memory_dir": "/memory",
        "reference_tag": "object_task_t2_s0",
        "memory_inbox": "/memory/_internal/inbox/object_task_t2_s3",
        "session_number": 1,
        "session_max": 1,
        "output_dir": Path("/output"),
    },
    "robocasa": {
        "task_name": "OpenDrawer",
        "split": "target",
        "seed": 3,
        "recipe_tag": "OpenDrawer_target_s3",
        "mode": "eval",
        "memory_profile": "hf",
        "reference_tag": "OpenDrawer_s0",
        "memory_dir": "/memory",
        "output_dir": Path("/output"),
    },
    "robodojo": {
        "task": "put_bottles_into_dustbin",
        "seed": 0,
        "layout": 0,
        "env_cfg_type": "arx_x5",
        "action_type": "joint",
        "recipe_tag": "put_bottles_into_dustbin_l0",
        "reference_tag": "put_bottles_into_dustbin_s0_l0",
        "task_summary": {"task": "put_bottles_into_dustbin", "rigid": ["bottle"]},
        "memory_dir": "/memory",
        "output_dir": Path("/output"),
    },
    "robolab": {"task": "BananaInBowlTask", "seed": 0, "policy_backend": "pi05"},
    "robotwin": {
        "task_name": "block_hammer_beat",
        "seed": 3,
        "task_config": "demo_randomized",
        "instruction": "pick up the hammer",
        "memory_dir": "/memory",
        "mode": "eval",
        "memory_profile": "hf",
        "reference_tag": "block_hammer_beat_s0",
        "output_dir": Path("/output"),
    },
    "franka": {
        "task_id": 1,
        "task_name": "vla_grasp",
        "instruction": "Use bounded analytic motion",
        "success_criteria": "object follows the gripper",
        "constraints": "1. Keep translation at or below 0.02 m",
        "output_dir": Path("/output"),
    },
    "dual_franka": {
        "task_id": 1,
        "task_name": "vla_grasp",
        "instruction": "Use bounded analytic motion",
        "setup": "",
        "success_criteria": "object follows the chosen gripper",
        "constraints": "1. Move exactly one arm per call",
        "output_dir": Path("/output"),
    },
    "efe": {
        "recipe_tag": "autobio-pickup-i00-standard_00000000",
        "mode": "eval",
        "task_name": "autobio-pickup-i00-standard",
        "instruction": "Pick up the tube.",
        "workdir": "/app",
        "memory_dir": "/memory",
        "skills": True,
        "output_dir": Path("/output"),
    },
}


def format_fields(template: str) -> set[str]:
    return {field_name for _, field_name, _, _ in Formatter().parse(template) if field_name is not None}


def test_registry_discovers_exactly_the_source_checkout_robots() -> None:
    assert enumerate_robots() == expected_robots
    for name in expected_robots:
        robot_spec = get_robot_spec(name)
        assert isinstance(robot_spec, RobotSpec)
        assert robot_spec.name == name
        assert callable(robot_spec.add_cli_args)
        assert callable(robot_spec.parse_config)
        assert callable(robot_spec.init_runtime)
        assert (robot_spec.flywheel is not None) == (name in {"libero", "robocasa", "robodojo", "robotwin"})


@pytest.mark.parametrize("robot_name", expected_robots)
def test_robot_prompts_render_from_public_spec(robot_name: str, tmp_path) -> None:
    robot_spec = get_robot_spec(robot_name)

    variables = dict(prompt_variables[robot_name])
    if robot_name == "robocasa":
        memory_dir = tmp_path / "robocasa"
        (memory_dir / "global").mkdir(parents=True)
        (memory_dir / "global/GLOBAL_MEMORY.md").write_text("# Global memory\n")
        variables["memory_dir"] = str(memory_dir)
    system = robot_spec.prompts.render("system", variables=variables)
    user = robot_spec.prompts.render("user", variables=prompt_variables[robot_name])

    assert system.strip()
    assert user.strip()
    assert "{{" not in system
    assert "{{" not in user


@pytest.mark.parametrize(("mode", "memory_profile"), [("eval", "hf"), ("eval", "local"), ("explore", "local")])
def test_libero_prompts_observe_task_before_reading_memory(mode: str, memory_profile: str) -> None:
    variables = {**prompt_variables["libero"], "mode": mode, "memory_profile": memory_profile}
    prompts = get_robot_spec("libero").prompts
    system = prompts.render("system", variables=variables)
    user = prompts.render("user", variables=variables)
    workflow = system.split("\nWORKFLOW\n", 1)[1]
    memory_step = "READ EACH AVAILABLE LOCAL MEMORY LAYER" if mode == "eval" and memory_profile == "local" else "READ MEMORY"

    assert workflow.index("READ THE GUIDES") < workflow.index("INSPECT INITIAL STATE") < workflow.index(memory_step)
    if mode != "eval" or memory_profile != "local":
        assert workflow.index("INSPECT INITIAL STATE") < workflow.index("READ SEED-0 STRATEGY REFERENCES")
    assert "READ MEMORY FIRST" not in system
    begin = user.split("\nBEGIN\n", 1)[1]
    assert begin.index("view_env_state") < begin.index("task_language") < begin.index("memory")


@pytest.mark.parametrize("robot_name", expected_robots)
def test_dashboard_metadata_has_consistent_fields_and_runtime_components(robot_name: str) -> None:
    robot_spec = get_robot_spec(robot_name)
    argument_parser = ArgumentParser()
    robot_spec.add_cli_args(argument_parser, use_dashboard=True)
    if robot_name in robots_without_dashboard:
        assert robot_spec.resolve_dashboard is None
        return
    dashboard = robot_spec.resolve_dashboard(argument_parser.parse_args([]))
    assert dashboard is not None

    task = dashboard["task"]
    fields = tuple(field["name"] for field in task["fields"])
    assert task["command"] == "/harnessvla-task"
    assert len(fields) == len(set(fields))
    assert format_fields(task["display"]) <= set(fields)
    assert format_fields(task["output_slug"]) <= set(fields)

    components = dashboard["runtime_components"]
    component_names = tuple(component["name"] for component in components)
    assert len(component_names) == len(set(component_names))
    assert {component["scope"] for component in components} <= {"unique", "shared"}


def test_run_config_and_robot_spec_are_frozen_contract_values() -> None:
    config = RunConfig(recipe_tag="recipe", output_dir=Path("output"), prompt_vars={"seed": 1}, task_desc={"task": "demo"})
    with pytest.raises(FrozenInstanceError):
        config.recipe_tag = "changed"  # type: ignore[misc]

    robot_spec = get_robot_spec("libero")
    with pytest.raises(FrozenInstanceError):
        robot_spec.name = "changed"  # type: ignore[misc]


def test_robotwin_runtime_contracts_contain_execution_critical_metadata() -> None:
    env_contract = env_runtime_contract(task_name="block_hammer_beat", task_config="demo_clean", seed=7, max_episode_steps=123)
    assert env_contract["runtime"] == "rlinf_robotwin_env"
    assert env_contract["seed"] == 7
    assert env_contract["seed_mode"] == "exact"
    assert env_contract["action_layouts"] == ["qpos14", model_spec.action_layout]
    assert env_contract["execution"]["step_limit"] == 123
    assert env_contract["extensions"]["render_camera"]["camera_names"] == list(robotwin_camera_names)

    vla_contract = vla_runtime_contract()
    assert vla_contract == {
        "runtime": "lingbotvla",
        "policy_name": model_spec.policy_name,
        "camera_order": list(model_spec.camera_order),
        "state_layout": model_spec.state_layout,
        "action_layout": model_spec.action_layout,
        "use_length": model_spec.use_length,
    }

    env_contract["action_layouts"].append("mutated")
    vla_contract["camera_order"].append("mutated")
    assert "mutated" not in env_runtime_contract(task_name="block_hammer_beat", task_config="demo_clean", seed=7)["action_layouts"]
    assert "mutated" not in vla_runtime_contract()["camera_order"]
