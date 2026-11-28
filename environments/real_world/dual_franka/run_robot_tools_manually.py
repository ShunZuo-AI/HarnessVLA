#!/usr/bin/env python3
# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: E402
"""针对现有 Dual Franka 服务手动调用一个运动原语并查看结果。"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from environments.real_world.dual_franka.planner_tools.arm_actions_and_observations import DualFrankaPrimitives, dump_state, view_env_state
from environments.real_world.dual_franka.planner_tools.planner_tool_registration import DualFrankaToolkit
from environments.real_world.dual_franka.register_robot_environment import add_runtime_cli_args
from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import default_config
from environments.real_world.dual_franka.robot_observations import camera_pixels_to_robot_coordinates as dual_franka_perception
from environments.real_world.franka.planner_tools.arm_actions_and_observations import view_camera_meta
from environments.real_world.franka.robot_connection_and_control.load_robot_settings import load_mapping, require_mapping, set_robot_config_path
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.memory.task_memory_manager import MemoryManager
from harnessvla.robots.components.pi05_vla_client import Pi05VLAClient
from harnessvla.robots.components.sam3_client import Sam3Client
from harnessvla.session import EnvState
from harnessvla.utils.project_paths_and_devices import get_repo_root
from harnessvla.utils.rpc import make_rpc_client, wait_for_ready

reset_spec: dict[str, Any] = {
    "name": "reset",
    "description": ("Manual-only full environment reset to the configured initial posture. This is intentionally not exposed as a planner primitive."),
    "input_schema": {"type": "object", "properties": {}},
}


def tool_spec_map(*, include_manual: bool = False) -> dict[str, dict[str, Any]]:
    specifications = {
        tool.name: {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema} for tool in DualFrankaToolkit.declared_tools()
    }
    if include_manual:
        specifications[str(reset_spec["name"])] = reset_spec
    return specifications


def registered_tool_names() -> set[str]:
    """列出当前代码实际注册的双臂 Franka 工具。"""
    return set(tool_spec_map())


def manual_primitive_names() -> set[str]:
    """列出注册工具和脚本支持的人工辅助操作。"""
    return set(tool_spec_map(include_manual=True))


vla_primitives = {"vla_right_grasp", "vla_handoff", "vla_left_place"}
sam3_primitives = {"segment"}


def example_value(schema: dict[str, Any], name: str) -> Any:
    if "default" in schema:
        return schema["default"]
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    schema_type = schema.get("type")
    if schema_type == "string":
        return name
    if schema_type == "integer":
        return int(schema.get("minimum", 0))
    if schema_type == "number":
        return float(schema.get("minimum", 0.0))
    if schema_type == "boolean":
        return False
    if schema_type == "array":
        min_items = int(schema.get("minItems", 1))
        item_schema = schema.get("items")
        item_schema = item_schema if isinstance(item_schema, dict) else {}
        return [example_value(item_schema, name) for _ in range(min_items)]
    if schema_type == "object":
        return example_params({"input_schema": schema})
    return None


def example_params(spec: dict[str, Any]) -> dict[str, Any]:
    input_schema = spec.get("input_schema")
    if not isinstance(input_schema, dict):
        return {}
    properties = input_schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    required = input_schema.get("required")
    names = required if isinstance(required, list) and required else properties.keys()
    return {str(name): example_value(properties.get(name, {}), str(name)) for name in names if isinstance(properties.get(name, {}), dict)}


def schema_payload(name: str) -> dict[str, Any]:
    specifications = tool_spec_map(include_manual=True)
    try:
        spec = specifications[name]
    except KeyError as exception:
        known = sorted(specifications)
        raise SystemExit(f"unknown primitive {name!r}; known={known}") from exception
    return {"primitive": name, "description": spec.get("description", ""), "input_schema": spec.get("input_schema", {})}


def example_payload(name: str) -> dict[str, Any]:
    spec = schema_payload(name)
    if name == "segment":
        return {"primitive": name, "params": {"camera": "d455", "prompt": "target object", "target_name": "target"}}
    return {"primitive": name, "params": example_params(spec)}


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{type(value).__name__} len={len(value)}>"
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def strip_for_json(value: Any) -> Any:
    """写入可读 JSON 前移除大型和私有二进制字段。"""
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("_image_"):
                output[key] = json_default(item)
            else:
                output[key] = strip_for_json(item)
        return output
    if isinstance(value, list):
        return [strip_for_json(item) for item in value]
    if isinstance(value, tuple):
        return [strip_for_json(item) for item in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return json_default(value)
    return value


class ManualDualFrankaEnv:
    """创建不在构造时自动重置的轻量环境客户端。"""

    def __init__(self, endpoint: str):
        self._client = make_rpc_client(endpoint)
        self.meta = self._client.call("env.get_env_meta", timeout_s=30.0)

    def reset(self) -> dict[str, Any]:
        return self._client.call("env.reset", timeout_s=180.0)

    def get_robot_state(self) -> dict[str, Any]:
        return self._client.call("env.get_robot_state", timeout_s=30.0)

    def get_observation(self) -> dict[str, Any]:
        return self._client.call("env.get_observation", timeout_s=30.0)

    def get_camera_meta(self) -> dict[str, Any] | None:
        return self._client.call("env.get_camera_meta", timeout_s=30.0)

    def move_arm_by_xyz_offset(self, arm: str, delta_xyz: np.ndarray | list[float]) -> dict[str, Any]:
        return self._client.call("env.move_delta", kwargs={"arm": arm, "delta_xyz": np.asarray(delta_xyz, dtype=np.float32)}, timeout_s=120.0)

    def rotate_arm_by_rpy_offset(self, arm: str, delta_rpy: np.ndarray | list[float]) -> dict[str, Any]:
        return self._client.call("env.rotate_delta", kwargs={"arm": arm, "delta_rpy": np.asarray(delta_rpy, dtype=np.float32)}, timeout_s=120.0)

    def set_gripper_open(self, arm: str, *, open: bool) -> dict[str, Any]:
        return self._client.call("env.set_gripper", kwargs={"arm": arm, "open": bool(open)}, timeout_s=120.0)

    move_delta = move_arm_by_xyz_offset
    rotate_delta = rotate_arm_by_rpy_offset
    set_gripper = set_gripper_open

    def recover_joint_posture(self, *, reason: str = "", return_to_start: bool = True) -> dict[str, Any]:
        return self._client.call("env.recover_joint_posture", kwargs={"reason": reason, "return_to_start": bool(return_to_start)}, timeout_s=240.0)

    def chunk_step(self, actions: np.ndarray) -> dict[str, Any]:
        return self._client.call("env.chunk_step", kwargs={"actions": np.asarray(actions, dtype=np.float32)}, timeout_s=300.0)


def build_parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(description="Run one manual Dual-Franka HarnessVLA primitive/tool call.")
    add_runtime_cli_args(argument_parser)
    argument_parser.set_defaults(robot_config=os.environ.get("HARNESSVLA_ROBOT_CONFIG", str(default_config)))
    argument_parser.add_argument("--instruction", help="Override vla.instruction from the robot config.")
    argument_parser.add_argument("--primitive", default=None)
    argument_parser.add_argument("--params", default="{}", help="JSON object passed as primitive/tool params.")
    argument_parser.add_argument("--schema", default=None, help="Print the registered input schema for one primitive and exit.")
    argument_parser.add_argument("--example", default=None, help="Print a minimal example payload for one primitive and exit.")
    argument_parser.add_argument("--list-primitives", action="store_true")
    argument_parser.add_argument("--no-ready-check", action="store_true")
    argument_parser.add_argument("--timeout-s", type=float, default=600.0)
    argument_parser.add_argument("--output-dir", default=None, help="Directory for result.json and captured states/images.")
    argument_parser.add_argument("--no-dump-state", action="store_true", help="Do not capture a post-call state/images manifest.")
    return argument_parser


def load_payload(args: argparse.Namespace) -> dict[str, Any]:
    if not args.primitive:
        raise ValueError("provide --primitive, --schema, --example, or --list-primitives")
    payload = {"primitive": args.primitive, "params": json.loads(args.params)}
    primitive = payload.get("primitive")
    parameters = payload.get("params", {})
    if not isinstance(primitive, str) or not primitive:
        raise ValueError("payload.primitive must be a non-empty string")
    if not isinstance(parameters, dict):
        raise ValueError("payload.params must be a JSON object")
    if primitive == "reset":
        if parameters:
            raise ValueError("reset does not accept parameters")
    else:
        tools = {tool.name: tool for tool in DualFrankaToolkit.declared_tools()}
        if primitive not in tools:
            raise ValueError(f"unknown primitive {primitive!r}")
        tools[primitive].args_schema.model_validate(parameters, strict=True)
    return {"primitive": primitive, "params": parameters}


def default_output_dir(primitive: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return get_repo_root() / "logs" / f"{stamp}-manual-{primitive}"


def call_readonly_tool(
    primitive: str, params: dict[str, Any], *, primitives: DualFrankaPrimitives, state: EnvState, sam3_client: Sam3Client | None, dump_state_enabled: bool
) -> dict[str, Any]:
    if primitive == "describe_dual_franka_setup":
        return primitives.describe_dual_franka_setup().to_dict()
    if primitive == "view_env_state":
        if dump_state_enabled:
            dump_state(primitives, state, command={"action": "view_env_state", "params": params}, result=None, elapsed_s=None)
            return view_env_state(state=state, **params).to_dict()
        return {
            "step_idx": None,
            "state": primitives.env.get_robot_state(),
            "camera_meta": primitives.env.get_camera_meta() or {},
            "images": [],
            "artifact_images": [],
            "note": ("--no-dump-state skips observation/image capture; omit it to record camera artifacts for view_env_state/back_project/segment."),
        }
    if primitive == "view_camera_meta":
        if dump_state_enabled:
            dump_state(primitives, state, command={"action": "view_camera_meta", "params": params}, result=None, elapsed_s=None)
            return view_camera_meta(state=state, **params).to_dict()
        return {"step": None, "camera_meta": primitives.env.get_camera_meta() or {}}
    if primitive == "back_project":
        if state.latest_step is None:
            if not dump_state_enabled:
                raise RuntimeError("back_project requires a recorded RGBD snapshot; omit --no-dump-state so the manual tool can capture one first.")
            dump_state(primitives, state, command={"action": "snapshot_before_back_project", "params": {}}, result=None, elapsed_s=None)
        return dual_franka_perception.back_project(state=state, **params).to_dict()
    if primitive == "segment":
        if state.latest_step is None:
            if not dump_state_enabled:
                raise RuntimeError("segment requires a recorded RGBD snapshot; omit --no-dump-state so the manual tool can capture one first.")
            dump_state(primitives, state, command={"action": "snapshot_before_segment", "params": {}}, result=None, elapsed_s=None)
        return dual_franka_perception.segment(state=state, sam3_client=sam3_client, **params).to_dict()
    raise KeyError(primitive)


def call_mutating_primitive(primitive: str, params: dict[str, Any], *, env: ManualDualFrankaEnv, primitives: DualFrankaPrimitives) -> dict[str, Any]:
    if primitive == "reset":
        return env.reset()
    if primitive in registered_tool_names():
        handler = getattr(primitives, primitive)
        return handler(**params).to_dict()
    raise KeyError(primitive)


def call_toolkit_tool(
    primitive: str,
    params: dict[str, Any],
    *,
    env: ManualDualFrankaEnv,
    model: Pi05VLAClient | None,
    sam3_client: Sam3Client | None,
    output_dir: Path,
    instruction: str | None,
) -> dict[str, Any]:
    toolkit = DualFrankaToolkit(
        runtime_kwargs={"env": env, "model": model, "task_description": "", "vla_instruction": instruction, "sam3_client": sam3_client},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(output_dir / "memory", memory_access="inbox_write", inbox_cell_tag=f"manual_{primitive}"),
        mode="exploration",
        attempts_per_session=2,
        state_output_dir=output_dir,
    )
    try:
        return toolkit.execute_tool(primitive, params).to_dict()
    finally:
        toolkit.close()


@contextmanager
def connect_components(args: argparse.Namespace, output_dir: Path, primitive: str) -> Iterator[tuple[Any, Pi05VLAClient | None, Sam3Client | None]]:
    """按标准运行流程启动缺失服务，仅停止自有进程。"""
    from environments.real_world.dual_franka.register_robot_environment import initialize_robot_runtime

    components = set()
    if args.env_endpoint is None:
        components.add("env")
    if primitive in vla_primitives and args.am_endpoint is None:
        components.add("vla")
    if primitive in sam3_primitives and args.sam3_endpoint is None:
        components.add("sam3")
    daemons, runtime = initialize_robot_runtime(
        args, output_dir, NullDashboardEventSink(), components, task_description="", vla_instruction=args.instruction if primitive in vla_primitives else None
    )
    try:
        if args.env_endpoint is None:
            environment = runtime["env"]
        else:
            if not args.no_ready_check:
                wait_for_ready(make_rpc_client(args.env_endpoint), timeout_s=min(args.timeout_s, 60.0))
            environment = ManualDualFrankaEnv(args.env_endpoint)
        model = runtime.get("model")
        if primitive in vla_primitives and args.am_endpoint is not None:
            rpc_client = make_rpc_client(args.am_endpoint)
            if not args.no_ready_check:
                wait_for_ready(rpc_client, timeout_s=min(args.timeout_s, 60.0))
            model = Pi05VLAClient(rpc_client, embodiment="dual_franka")
        sam3 = runtime.get("sam3_client")
        if primitive in sam3_primitives and args.sam3_endpoint is not None:
            rpc_client = make_rpc_client(args.sam3_endpoint)
            if not args.no_ready_check:
                wait_for_ready(rpc_client, timeout_s=min(args.timeout_s, 60.0))
            sam3 = Sam3Client(rpc_client)
        if (
            args.env_endpoint is None
            and primitive not in {"reset", "request_scene_reset"}
            and any(definition.name == primitive and not definition.readonly for definition in DualFrankaToolkit.declared_tools())
        ):
            result = call_toolkit_tool(
                "request_scene_reset",
                {"reason": "Prepare a newly started environment for a manual skill"},
                env=environment,
                model=model,
                sam3_client=sam3,
                output_dir=output_dir / "initial_reset",
                instruction=args.instruction,
            )
            if result.get("error") or result.get("state_capture_error") or result.get("result", {}).get("ok") is not True:
                raise RuntimeError(f"Manual startup reset not completed: {result}")
        yield environment, model, sam3
    finally:
        for daemon in reversed(daemons):
            daemon.stop()


def main() -> int:
    argument_parser = build_parser()
    command_line_options = argument_parser.parse_args()

    if command_line_options.list_primitives:
        names = sorted(manual_primitive_names())
        print(json.dumps(names, indent=2))
        return 0
    if command_line_options.schema:
        print(json.dumps(schema_payload(command_line_options.schema), indent=2))
        return 0
    if command_line_options.example:
        print(json.dumps(example_payload(command_line_options.example), indent=2))
        return 0

    set_robot_config_path(command_line_options.robot_config)
    payload = load_payload(command_line_options)
    primitive = payload["primitive"]
    if primitive in vla_primitives:
        if command_line_options.instruction is None:
            config = load_mapping(command_line_options.robot_config)
            command_line_options.instruction = require_mapping(config.get("vla", {}), "vla").get("instruction")
        if not isinstance(command_line_options.instruction, str) or not command_line_options.instruction.strip():
            argument_parser.error("VLA skills require a non-empty --instruction or vla.instruction in the robot config")
    output_dir = Path(command_line_options.output_dir) if command_line_options.output_dir else default_output_dir(primitive)
    output_dir.mkdir(parents=True, exist_ok=True)

    with connect_components(command_line_options, output_dir, primitive) as (environment, model, sam3_client):
        return _execute_primitive(command_line_options, output_dir, payload, environment, model, sam3_client)


def _execute_primitive(
    args: argparse.Namespace, output_dir: Path, payload: dict[str, Any], env: Any, model: Pi05VLAClient | None, sam3_client: Sam3Client | None
) -> int:
    primitive = payload["primitive"]
    params = payload["params"]
    state = EnvState(output_dir)
    primitives = DualFrankaPrimitives(
        env=env, model=model, task_description="", vla_instruction=args.instruction, check_cancelled=lambda: None, sam3_client=sam3_client
    )

    started = time.perf_counter()
    readonly = {"describe_dual_franka_setup", "view_env_state", "view_camera_meta", "back_project", "segment"}
    used_toolkit_tool = False
    try:
        if primitive == "reset":
            used_toolkit_tool = True
            result = call_toolkit_tool(
                "request_scene_reset",
                {"reason": "Manual full posture reset"},
                env=env,
                model=model,
                sam3_client=sam3_client,
                output_dir=output_dir,
                instruction=args.instruction,
            )
        elif primitive in readonly:
            result = call_readonly_tool(
                primitive, params, primitives=primitives, state=state, sam3_client=sam3_client, dump_state_enabled=not args.no_dump_state
            )
        else:
            if primitive in registered_tool_names() and not hasattr(primitives, primitive):
                used_toolkit_tool = True
                result = call_toolkit_tool(
                    primitive, params, env=env, model=model, sam3_client=sam3_client, output_dir=output_dir, instruction=args.instruction
                )
            else:
                result = call_mutating_primitive(primitive, params, env=env, primitives=primitives)
    except KeyError:
        known = sorted(manual_primitive_names())
        raise SystemExit(f"unknown primitive {primitive!r}; known={known}")
    elapsed_s = time.perf_counter() - started

    if not args.no_dump_state and not used_toolkit_tool and primitive not in {"view_env_state", "view_camera_meta", "back_project", "segment"}:
        try:
            dump_state(primitives, state, command={"action": primitive, "params": params}, result=result, elapsed_s=elapsed_s)
        except Exception as exc:  # Preserve the primitive result on capture failure.
            result = {
                "ok": bool(result.get("ok")) if isinstance(result, dict) else None,
                "primitive_result": result,
                "state_dump_error": f"{type(exc).__name__}: {exc}",
            }

    out = strip_for_json({"primitive": primitive, "params": params, "elapsed_s": elapsed_s, "output_dir": str(output_dir), "result": result})
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(out, indent=2, default=json_default))
    print(json.dumps(out, indent=2, default=json_default))
    print(f"\n[result] {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
