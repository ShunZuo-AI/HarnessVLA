# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""确保硬件独占，启动前检查已有 CAN 连接。"""

from __future__ import annotations
import fcntl
import hashlib
import os
from pathlib import Path


class HardwareLease:
    """锁定 HarnessVLA 写入端并拒绝已有 CAN 订阅。"""

    def __init__(self, channels: list[str], *, lock_dir: Path = Path("/tmp")):
        if len(channels) != len(set(channels)) or not all(channels):
            raise ValueError("YAM follower CAN channels must be nonempty and distinct")
        self.channels = channels
        self.lock_dir = lock_dir
        self._files = []

    def acquire(self) -> None:
        try:
            for channel in sorted(self.channels):
                channel_digest = hashlib.sha256(channel.encode()).hexdigest()[:16]
                stream = (self.lock_dir / f"harnessvla-yam-can-{channel_digest}.lock").open("a+")
                self._files.append(stream)
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError(f"CAN {channel} is owned by another HarnessVLA process") from error
                stream.seek(0)
                stream.truncate()
                stream.write(f"pid={os.getpid()} channel={channel}\n")
                stream.flush()
        except BaseException:
            self.close()
            raise

    def check_subscriptions(self, *, proc_root: Path = Path("/proc/net/can")) -> None:
        files = list(proc_root.glob("rcvlist_*"))
        if not files:
            raise RuntimeError("Cannot verify SocketCAN ownership: receive lists unavailable")
        for path in files:
            for line in path.read_text().splitlines():
                fields = line.split()
                if fields and fields[0] in {*self.channels, "any"}:
                    raise RuntimeError(f"Active CAN subscription on {fields[0]}; support all four arms and stop its owner normally before starting HarnessVLA")

    def close(self) -> None:
        for stream in reversed(self._files):
            stream.close()
        self._files.clear()
