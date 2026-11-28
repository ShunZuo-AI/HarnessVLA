# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""管理 RPC 子进程、端口和父进程退出监控。"""

from __future__ import annotations
import os
import select
import socket
import subprocess
import threading
from typing import Callable
from harnessvla.utils.project_paths_and_devices import get_repo_root, get_robot_runtime_directory
from harnessvla.utils.run_logging import get_logger

logger = get_logger("daemon")


# Child side


class ParentDeathWatcher:
    """可取消地监听标准输入结束，不访问缓冲读取器。"""

    def __init__(self, on_death: Callable[[], None], fd: int = 0) -> None:
        self._on_death = on_death
        self._fd = fd
        self._stop = threading.Event()
        # Owners stop and join this thread. A startup exception must not keep
        # the interpreter alive; raw fd reads are safe during finalization.
        self._thread = threading.Thread(target=self._run, name="parent-watch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([self._fd], [], [], 0.1)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            try:
                data = os.read(self._fd, 4096)
            except OSError:
                return
            if not data:
                if not self._stop.is_set():
                    self._on_death()
                return

    def close(self) -> None:
        """停止轮询并等待监听线程退出。"""
        self._stop.set()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)


def watch_parent_death(on_death: Callable[[], None]) -> ParentDeathWatcher:
    """标准输入结束时在后台执行一次父进程退出回调。"""

    return ParentDeathWatcher(on_death)


# Parent side


def pick_free_port(host: str = "127.0.0.1") -> int:
    """返回指定主机上当前可用的 TCP 端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class ProcessDaemon:
    """管理服务子进程的启动、就绪检测和关闭。"""

    def __init__(self, name: str, cmd: list[str], *, env_overrides: dict[str, str] | None = None, log_path: str | None = None, cwd: str | None = None) -> None:
        self.name = name
        self.cmd = cmd
        self.subprocess_env = os.environ.copy()
        self.subprocess_env.update(env_overrides or {})
        # Put the RLinf checkout first on the child's PYTHONPATH
        runtime_directory = str(get_robot_runtime_directory())
        pythonpath = self.subprocess_env.get("PYTHONPATH", "")
        self.subprocess_env["PYTHONPATH"] = f"{runtime_directory}{os.pathsep}{pythonpath}" if pythonpath else runtime_directory
        self.log_path = log_path
        self.cwd = cwd
        self._proc: subprocess.Popen | None = None
        self._log_file = None

    def poll(self) -> int | None:
        """返回子进程退出码，运行中或未启动时返回 None。"""
        return self._proc.poll() if self._proc is not None else None

    def start(self) -> None:
        """启动子进程，不等待服务就绪。"""
        self._log_file = open(self.log_path, "a") if self.log_path else open(os.devnull, "w")
        try:
            self._proc = subprocess.Popen(
                self.cmd,
                # stdin pipe lets the child detect our death via EOF; see
                # watch_parent_death above.
                stdin=subprocess.PIPE,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                env=self.subprocess_env,
                cwd=self.cwd or get_repo_root(),
            )
        except Exception:
            self._log_file.close()
            self._log_file = None
            raise
        logger.info("%s spawned (pid=%s)", self.name, self._proc.pid)

    def stop(self, timeout: float = 15.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            # Closing the parent-watch pipe lets cooperative servers unwind
            # their RPC/facade cleanup and exit with status 0.
            if "--parent-watch" in self.cmd and self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                    self._proc.wait(timeout=timeout)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    pass
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.close()
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
