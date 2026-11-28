# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# 提供现场操作员使用的诊断入口。
"""提供操作员诊断，不运行规划器或隐式归位。"""

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from environments.real_world.yam.register_robot_environment import add_runtime_args

    argument_parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(argument_parser, required=True)
    argument_parser.add_argument(
        "--mode", required=True, choices=("primitives", "vla"), help="primitives: manual motion checks; vla: inference and execution checks"
    )
    argument_parser.add_argument("--output-dir", type=Path, default=None)
    argument_parser.add_argument("--memory-dir", type=Path, default=None)
    argument_parser.set_defaults(dashboard=False, explore=False)
    return argument_parser


def main(argv: list[str] | None = None) -> int:
    """启动人工值守的 YAM 诊断终端。"""
    argument_parser = build_parser()
    command_line_options = argument_parser.parse_args(argv)
    try:
        return run_session(command_line_options)
    except ValueError as error:
        argument_parser.error(str(error))


def run_session(args: argparse.Namespace) -> int:
    """连接已有服务并执行显式操作员命令。"""
    from environments.real_world.yam.manual_control.test_action_model import VLATest
    from environments.real_world.yam.planner_tools.arm_and_gripper_actions import YamPrimitives
    from environments.real_world.yam.register_robot_environment import initialize_robot_runtime, parse_run_config
    from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
    from harnessvla.utils.rpc import make_rpc_client

    if not args.env_endpoint:
        raise ValueError("--env-endpoint is required")
    if args.mode == "vla" and (args.task_id == 0 or not args.am_endpoint or args.without_vla):
        raise ValueError("VLA diagnostics require task 1 or 2 and --am-endpoint")
    rpc_client = make_rpc_client(args.env_endpoint)
    if rpc_client.call("env.is_started", timeout_s=5) is not True:
        raise RuntimeError("Start hardware in the operator terminal first; diagnostics never power on")
    config = parse_run_config(args)
    selected = {"env", "vla"} if args.mode == "vla" else {"env"}
    _, kwargs = initialize_robot_runtime(args, config.output_dir, NullDashboardEventSink(), selected)
    p = YamPrimitives(**kwargs, check_cancelled=lambda: None)
    test = VLATest(p, config.output_dir)
    log = Path(config.output_dir) / "diagnostics.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"YAM {args.mode} checks", flush=True)
    print(
        'One JSON command per line: {"tool":"status"}; primitive checks: move_to/rotate_wrist/set_gripper/release; VLA checks: infer, execute with use_length. quit exits and holds. Stop the Dashboard Agent before using this console.',
        flush=True,
    )
    uncertain = False
    try:
        while True:
            try:
                line = input("yam> ").strip()
            except EOFError:
                break
            if line in {"quit", "exit"}:
                break
            event = {"input": line, "diagnostic_only": True}
            try:
                request = json.loads(line)
                name = request["tool"]
                arguments = request.get("arguments", {})
                allowed = {"status", "stop"} | ({"move_to", "rotate_wrist", "set_gripper", "release"} if args.mode == "primitives" else {"infer", "execute"})
                if name not in allowed:
                    raise ValueError(f"tool not allowed in {args.mode} mode")
                if name == "status":
                    result = p.status()
                elif name == "stop":
                    result = p.env.request_stop()
                elif uncertain:
                    raise RuntimeError("Previous operation failed; reconcile live state and restart console")
                else:
                    try:
                        if name in {"infer", "execute"}:
                            result = getattr(test, name)(**arguments)
                        else:
                            if not p.status()["can_continue"]:
                                raise RuntimeError("Control not ready; use the operator receipt protocol")
                            result = getattr(p, name)(**arguments)
                    except Exception:
                        uncertain = True
                        raise
                event["result"] = result
            except Exception as exc:
                event["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                p.stop_recording()  # no growing in-memory video buffer
            with log.open("a") as stream:
                stream.write(json.dumps(event, default=str) + "\n")
            print(json.dumps(event, default=str), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        p.env.request_stop()
        print("Stopped and holding. No home, release, shutdown or success memory was generated.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
