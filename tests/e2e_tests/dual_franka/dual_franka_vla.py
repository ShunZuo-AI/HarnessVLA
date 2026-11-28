# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 双 Franka 真实动作模型诊断脚本，用于人工监督下的模型和执行检查。
"""通过现有 RPC 执行操作员触发的 VLA 部署诊断。"""

from __future__ import annotations
import argparse
import json
import signal
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
from environments.real_world.dual_franka.register_robot_environment import add_runtime_cli_args, initialize_robot_runtime
from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import default_config
from environments.real_world.franka.robot_connection_and_control.load_robot_settings import load_mapping, require_mapping, set_robot_config_path
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.utils.run_logging import get_logger, init_output_dir

logger = get_logger("dual_franka.vla_test")


def save_record(path: Path, value: Any) -> None:
    """无损保存数组和 JSON 元数据，不使用 pickle。"""
    arrays = {}

    def encode(item, key="root"):
        if isinstance(item, np.ndarray):
            arrays[key] = item
            return {"array": key, "shape": list(item.shape), "dtype": str(item.dtype)}
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, dict):
            return {str(k): encode(v, key + "/" + str(k)) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [encode(v, key + "/" + str(i)) for i, v in enumerate(item)]
        return item

    metadata = encode(value)
    np.savez_compressed(str(path) + ".npz", **arrays)
    Path(str(path) + ".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


def validate_observation(obs: dict[str, Any]) -> None:
    """推理前拒绝格式错误的策略输入。"""
    state = np.asarray(obs["states"])
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite 20-D state, got {state.shape}")
    main, extras = np.asarray(obs["main_images"]), np.asarray(obs["extra_view_images"])
    if main.ndim != 3 or main.shape[-1] != 3:
        raise ValueError(f"Expected left wrist HWC RGB, got {main.shape}")
    if extras.ndim != 4 or extras.shape[0] != 2 or extras.shape[-1] != 3:
        raise ValueError(f"Expected [base, right wrist] RGB, got {extras.shape}")
    if main.dtype != np.uint8 or extras.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB images")


def validate_actions(actions: Any, workspace: dict[str, Any], expected_steps: int) -> np.ndarray:
    """校验动作形状、数值、旋转和工作空间限制。"""
    actions = np.asarray(actions)
    if actions.shape != (expected_steps, 20) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite actions [{expected_steps},20], got {actions.shape}")
    for arm, offset in enumerate((0, 10)):
        xyz = actions[:, offset : offset + 3]
        low = np.asarray(workspace["ee_pose_limit_min"][arm][:3])
        high = np.asarray(workspace["ee_pose_limit_max"][arm][:3])
        if np.any(xyz < low) or np.any(xyz > high):
            raise ValueError(f"Arm {arm} predicted TCP outside configured XYZ workspace; rejected, not clipped")
        rotation = actions[:, offset + 3 : offset + 9]
        if np.any(np.linalg.norm(np.cross(rotation[:, :3], rotation[:, 3:]), axis=1) < 1e-6):
            raise ValueError(f"Arm {arm} predicted degenerate rot6d")
    return actions.astype(np.float32)


class DeploymentTest:
    """记录并执行策略动作块，不依赖任务专属技能。"""

    def __init__(
        self, env: Any, model: Any, output: Path, workspace: dict[str, Any], prompt: str, expected_steps: int, stopped: Callable[[], bool] = lambda: False
    ) -> None:
        self.env, self.model = env, model
        self.output, self.workspace = Path(output), workspace
        self.prompt = prompt
        self.index = 0
        self.execution_uncertain = False
        self.episode_done = False
        self.stopped = stopped
        if expected_steps <= 0:
            raise ValueError("expected action steps must be positive")
        self.expected_steps = expected_steps

    def chunk(self) -> dict[str, Any]:
        """记录一次预测，动作之间检查停止信号。"""
        if self.execution_uncertain:
            raise RuntimeError("Execution state uncertain; check the robot and restart")
        if self.episode_done:
            raise RuntimeError("Episode ended; reset before running again")
        if self.stopped():
            raise KeyboardInterrupt
        self.index += 1
        path = self.output / f"vla_{self.index:06d}"
        record = {"prompt": self.prompt, "timestamp": time.time(), "steps_executed": 0}
        try:
            observation = dict(self.env.get_observation())
            observation["task_descriptions"] = self.prompt
            record["input"] = observation
            validate_observation(observation)
            start = time.monotonic()
            actions = self.model.predict(observation, options={"mode": "eval"})
            record["inference_seconds"] = time.monotonic() - start
            record["actions"] = np.asarray(actions)
            actions = validate_actions(actions, self.workspace, self.expected_steps)
            save_record(path, record)
            if self.stopped():
                raise KeyboardInterrupt
            try:
                for action in actions:
                    if self.stopped():
                        raise KeyboardInterrupt
                    result = self.env.chunk_step(action[None, :])
                    record["steps_executed"] += 1
                    record["result"] = result
                    if result.get("error") or result.get("ok") is False:
                        raise RuntimeError(f"Environment action failed: {result}")
                    self.episode_done = bool(result.get("terminated") or result.get("truncated"))
                    if self.episode_done:
                        break
                record["robot_state_after"] = self.env.get_robot_state()
            except BaseException:
                self.execution_uncertain = True
                raise
            record["ok"] = True
            return {
                "ok": True,
                "actions": record["steps_executed"],
                "terminated": bool(record["result"].get("terminated")),
                "truncated": bool(record["result"].get("truncated")),
                "record": str(path),
            }
        except BaseException as exception:
            record["ok"], record["error"] = False, f"{type(exception).__name__}: {exception}"
            raise
        finally:
            save_record(path, record)

    def reset(self) -> dict[str, Any]:
        """重置同一环境前要求操作员恢复场景。"""
        from environments.real_world.dual_franka.run_robot_tools_manually import call_toolkit_tool

        if self.execution_uncertain:
            raise RuntimeError("Execution state uncertain; check the robot and restart")
        self.episode_done = True
        result = call_toolkit_tool(
            "request_scene_reset",
            {"reason": "Prepare for another VLA rollout"},
            env=self.env,
            model=self.model,
            sam3_client=None,
            output_dir=self.output / f"reset_{time.time_ns()}",
            instruction=self.prompt,
        )
        if result.get("error") or result.get("state_capture_error") or result.get("result", {}).get("ok") is not True:
            raise RuntimeError(f"Reset not completed: {result}")
        self.episode_done = False
        return result


def run_console(session: DeploymentTest, read: Callable[[str], str] = input, emit: Callable[[str], None] = print) -> None:
    """按操作员显式命令运行有限或连续轨迹。"""
    help_text = "run N | run (continuous) | reset | quit"
    emit(help_text)
    emit("Ctrl-C or the STOP file exits; neither is a hardware emergency stop.")
    while not session.stopped():
        try:
            line = read("vla> ").strip()
            if not line:
                continue
            command, _, arg = line.partition(" ")
            if command == "quit" and not arg:
                break
            if command == "reset" and not arg:
                emit(json.dumps(session.reset(), ensure_ascii=False))
            elif command == "run":
                remaining = int(arg) if arg.strip() else None
                if remaining is not None and remaining <= 0:
                    raise ValueError("run N requires a positive integer")
                while remaining is None or remaining > 0:
                    result = session.chunk()
                    emit(json.dumps(result, ensure_ascii=False))
                    if result["terminated"] or result["truncated"]:
                        break
                    if remaining is not None:
                        remaining -= 1
            else:
                raise ValueError(help_text)
        except (KeyboardInterrupt, EOFError):
            break
        except Exception as exception:
            emit(f"Failed: {exception}; no automatic retry")


def run_session(args: argparse.Namespace) -> int:
    """管理环境和模型服务，不执行初始重置。"""
    if args.expected_action_steps is not None and args.expected_action_steps <= 0:
        raise ValueError("expected action steps must be positive")
    args.robot_config = args.robot_config or str(default_config)
    data = load_mapping(args.robot_config)
    instruction = args.instruction or require_mapping(data.get("vla", {}), "vla").get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Set --instruction or vla.instruction in the robot config")
    set_robot_config_path(args.robot_config)
    output = Path(args.output_dir or Path("logs") / datetime.now().strftime("%Y%m%d-%H%M%S-vla-test")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    init_output_dir(output)
    stop_file = Path(args.stop_file or output / "STOP").resolve()
    if stop_file.exists():
        raise ValueError(f"stop file already exists: {stop_file}")
    stopped = threading.Event()

    def request_stop(signum, frame):
        stopped.set()
        raise KeyboardInterrupt

    with ExitStack() as stack:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(signum, request_stop)
            stack.callback(signal.signal, signum, previous)
        daemons, runtime = initialize_robot_runtime(args, output, NullDashboardEventSink(), {"env", "vla"}, task_description="", vla_instruction=instruction)
        for daemon in daemons:
            stack.callback(daemon.stop)
        model = runtime["model"]
        expected_steps = args.expected_action_steps
        if expected_steps is None:
            expected_steps = int(model.status(timeout_s=10)["action_chunk"])
        session = DeploymentTest(
            runtime["env"], model, output, data["workspace"], instruction, expected_steps, stopped=lambda: stopped.is_set() or stop_file.exists()
        )
        save_record(
            output / "deployment",
            {"instruction": instruction, "expected_action_steps": expected_steps, "robot_config": data, "camera_meta": runtime["env"].get_camera_meta()},
        )
        logger.info("No initial reset. Logs: %s; stop file: %s", output, stop_file)
        run_console(session)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构造与任务无关的 VLA 测试命令。"""
    argument_parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_cli_args(argument_parser)
    argument_parser.add_argument("--instruction", help="Override vla.instruction from the robot config")
    argument_parser.add_argument("--expected-action-steps", type=int, default=None, help="Override the prediction chunk length reported by vla.status")
    argument_parser.add_argument("--output-dir", type=Path)
    argument_parser.add_argument("--stop-file", type=Path)
    return argument_parser


def main() -> int:
    """运行诊断命令行入口。"""
    return run_session(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
