# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""启动或连接 XPolicyLab WebSocket 策略服务，并适配为 HarnessVLA RPC。"""

from __future__ import annotations
import argparse
import atexit
import json
import os
import signal
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from harnessvla.robots.components.am_facade_base import BaseVLAFacade
from harnessvla.utils.manage_background_processes import ProcessDaemon
from harnessvla.utils.run_logging import get_logger

logger = get_logger("vla_server")


def add_backend_args(parser: argparse.ArgumentParser) -> None:
    """注册 XPolicyLab 启动与 WebSocket 参数。"""
    for name in ("task", "bench", "ckpt", "env-cfg-type", "action-type", "policy-root", "evaluation-id"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--policy-gpu", default=None)
    parser.add_argument("--policy-port", type=int, default=0)
    parser.add_argument("--policy-server-url")
    parser.add_argument("--output-dir", default=os.getcwd(), help="Directory for policy server logs")


def wait_for_port(host: str, port: int, timeout_s: float = 900) -> None:

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"policy server did not become ready on {host}:{port}")


def spawn_policy_server(args: argparse.Namespace) -> ProcessDaemon:
    """启动 Pi_05，默认沿用已有 GPU 可见性设置。"""
    pi05_root = args.policy_root
    if not pi05_root:
        raise ValueError("--policy-root is required for a local XPolicyLab server")
    launcher = os.path.join(pi05_root, "setup_eval_policy_server.sh")
    if not os.path.exists(launcher):
        raise RuntimeError(f"policy launcher not found: {launcher}")
    command = [
        "bash",
        launcher,
        args.bench,
        args.task,
        args.ckpt,
        args.env_cfg_type,
        args.action_type,
        "0",
        str(args.policy_gpu),
        "uv",
        str(args.policy_port),
        "localhost",
    ]
    overrides = None
    if args.policy_gpu is None:
        # 直接启动 Python 入口，保留调用方的 CUDA_VISIBLE_DEVICES。
        root = Path(pi05_root).resolve().parents[1]
        robot_info = json.loads((root / "utils/robot/_robot_info.json").read_text())[args.env_cfg_type]
        action_dim = sum(robot_info["arm_dim"]) + sum(robot_info["ee_dim"])
        command = [
            sys.executable,
            "-u",
            str(root / "setup_policy_server.py"),
            "--config_path",
            str(Path(pi05_root) / "deploy.yml"),
            "--overrides",
            f"port={args.policy_port}",
            "host=localhost",
            f"bench_name={args.bench}",
            f"task_name={args.task}",
            f"ckpt_name={args.ckpt}",
            f"env_cfg_type={args.env_cfg_type}",
            "seed=0",
            f"policy_name={Path(pi05_root).name}",
            f"action_type={args.action_type}",
            f"action_dim={action_dim}",
        ]
        overrides = {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.3", "PYTHONWARNINGS": "ignore::UserWarning"}
    logger.info("spawning policy server: %s", " ".join(command))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    daemon = ProcessDaemon(name="xpolicylab_policy", cmd=command, env_overrides=overrides, log_path=str(output_dir / "vla_server.log"), cwd=os.getcwd())
    try:
        daemon.start()
        wait_for_port("localhost", args.policy_port)
    except BaseException:
        daemon.stop()
        raise
    return daemon


def connect_policy(url: str, args: argparse.Namespace):
    from client_server.ws.model_client import WsModelClient

    return WsModelClient(
        url=url,
        evaluation_id=args.evaluation_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        trial_id=f"{args.task}-vla",
        action_case_id=f"{args.task}_case",
        repeat_index=None,
    )


class XPolicyLabVLAFacade(BaseVLAFacade):
    """将 Pi_05 WebSocket 策略接入统一 VLA 服务。"""

    def __init__(self, args: argparse.Namespace) -> None:
        if not args.task:
            raise ValueError("--task is required for XPolicyLab metadata")
        if not args.policy_server_url and not all((args.bench, args.ckpt, args.env_cfg_type, args.action_type, args.policy_port)):
            raise ValueError("Local XPolicyLab requires bench, ckpt, env-cfg-type, action-type and policy-port")
        self._policy_daemon = None
        self._model_client = None
        self._close_lock = threading.Lock()
        atexit.register(self.close)
        try:
            policy_url = args.policy_server_url
            if not policy_url:
                self._policy_daemon = spawn_policy_server(args)
                policy_url = f"ws://localhost:{args.policy_port}"
            logger.info("connecting to policy server: %s", policy_url)
            self._model_client = connect_policy(policy_url, args)
            self._ws_lock = threading.Lock()
            super().__init__()
        except BaseException:
            self.close()
            raise
        logger.info("policy client connected")

    def register_rpc_methods(self) -> None:
        super().register_rpc_methods()
        self._rpc["reset"] = self.reset

    def reset(self) -> dict[str, Any]:
        with self._ws_lock:
            self._model_client.call(func_name="reset")
        return {"ok": True}

    def predict(self, obs: dict[str, Any], options: dict | None = None) -> Any:
        del options
        with self._ws_lock:
            self._model_client.call(func_name="update_obs", obs=obs)
            rpc_response = self._model_client.call(func_name="get_action")
        if isinstance(rpc_response, dict) and "actions" in rpc_response:
            return rpc_response["actions"]
        return rpc_response

    def close(self) -> None:
        """即使 WebSocket 关闭失败，也释放自有策略进程。"""
        with self._close_lock:
            # Stop the GPU owner first; a broken WebSocket must not delay it.
            if self._policy_daemon is not None:
                self._policy_daemon.stop(timeout=5.0)
                self._policy_daemon = None
            if self._model_client is not None:
                try:
                    self._model_client.close()
                except Exception:  # noqa: BLE001
                    logger.warning("XPolicyLab client close failed", exc_info=True)
                self._model_client = None
            atexit.unregister(self.close)


def main() -> None:
    """运行 XPolicyLab 适配器并清理自有策略进程。"""
    argument_parser = argparse.ArgumentParser()
    add_backend_args(argument_parser)
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=0)
    argument_parser.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    argument_parser.add_argument("--cuda-device", type=int, default=None, help="GPU device exposed through CUDA_VISIBLE_DEVICES.")
    command_line_options = argument_parser.parse_args()

    if command_line_options.cuda_device is not None:
        target = str(command_line_options.cuda_device)
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None and prev != target:
            logger.warning("CUDA_VISIBLE_DEVICES=%s is already set; overriding with --cuda-device=%s", prev, command_line_options.cuda_device)
        os.environ["CUDA_VISIBLE_DEVICES"] = target

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    # ProcessDaemon.stop sends SIGTERM; unwind startup/serve and its cleanup.
    previous = signal.signal(signal.SIGTERM, terminate)
    facade = None
    try:
        facade = XPolicyLabVLAFacade(command_line_options)
        facade.serve(
            transport=command_line_options.transport,
            host=command_line_options.host,
            port=command_line_options.port,
            parent_watch=command_line_options.parent_watch,
        )
    finally:
        try:
            if facade is not None:
                facade.close()
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
