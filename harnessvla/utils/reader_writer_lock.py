# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""实现线程读写锁，协调共享状态访问。"""

from __future__ import annotations
import threading
from contextlib import contextmanager
from typing import Iterator


class RWLock:
    def __init__(self):
        self._condition = threading.Condition()
        self._reader_count = 0
        self._writer_active = False

    @contextmanager
    def read(self) -> Iterator[None]:
        with self._condition:
            while self._writer_active:
                self._condition.wait()
            self._reader_count += 1
        try:
            yield
        finally:
            with self._condition:
                self._reader_count -= 1
                if self._reader_count == 0:
                    self._condition.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        with self._condition:
            while self._writer_active or self._reader_count:
                self._condition.wait()
            self._writer_active = True
        try:
            yield
        finally:
            with self._condition:
                self._writer_active = False
                self._condition.notify_all()
