# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""处理交互式终端输入、快捷键、日志显示与用户补充指令。"""

from __future__ import annotations
import atexit
import contextlib
import logging
import queue
import sys
import threading
from collections.abc import Callable
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.bindings.named_commands import get_by_name
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style

#: Interactive-mode command tokens (case-insensitive). This module is the single
#: source of truth; ``api_loop`` imports ``QUIT_TOKENS`` for its steering checks.
quit_tokens = frozenset({"/quit", "/exit", "/q"})
help_tokens = frozenset({"/help", "/h", "help", "?"})
HELP_TEXT = """Interactive commands:
    /help, /h, help, ? Show this help.
    /quit, /exit, /q   End interactive mode.

At the first prompt, the built-in task is pre-filled — edit it and press Enter,
submit it as-is, or clear it to type your own task.
While the agent runs, type to steer it at the next turn.
"""


def handle_local_command(line: str, *, extra_help: str = "") -> bool:
    """处理终端交互命令，已处理时返回 True。"""
    if line.strip().lower() not in help_tokens:
        return False
    print(HELP_TEXT, end="")
    if extra_help:
        print(extra_help, end="")
    return True


@contextlib.contextmanager
def _route_console_logs_to_current_stdout():
    """通过当前标准输出转发终端日志。"""
    swapped: list[tuple[logging.StreamHandler, object]] = []
    package_logger = logging.getLogger("harnessvla")
    for handler in package_logger.handlers:
        if isinstance(handler, logging.FileHandler):
            continue
        if isinstance(handler, logging.StreamHandler):
            swapped.append((handler, handler.stream))
            handler.setStream(sys.stdout)
    try:
        yield
    finally:
        for handler, stream in swapped:
            handler.setStream(stream)


def build_interactive_key_bindings():
    """创建交互提示词编辑快捷键。"""
    bindings = KeyBindings()
    backward_word = get_by_name("backward-word")
    forward_word = get_by_name("forward-word")
    beginning_of_line = get_by_name("beginning-of-line")
    end_of_line = get_by_name("end-of-line")
    backward_kill_word = get_by_name("backward-kill-word")
    undo = get_by_name("undo")

    # Move one word left: Option/Alt+Left, Ctrl+Left, or Alt+b.
    @bindings.add("escape", "left", eager=True)
    @bindings.add("c-left", eager=True)
    @bindings.add("escape", "b", eager=True)
    def _word_left(event):
        backward_word.call(event)

    # Move one word right: Option/Alt+Right, Ctrl+Right, or Alt+f.
    @bindings.add("escape", "right", eager=True)
    @bindings.add("c-right", eager=True)
    @bindings.add("escape", "f", eager=True)
    def _word_right(event):
        forward_word.call(event)

    # Jump to line start / end: Home / End.
    @bindings.add("home", eager=True)
    def _line_start(event):
        beginning_of_line.call(event)

    @bindings.add("end", eager=True)
    def _line_end(event):
        end_of_line.call(event)

    # Delete the previous word: Option/Alt+Backspace.
    @bindings.add("escape", "backspace", eager=True)
    def _delete_word_left(event):
        backward_kill_word.call(event)

    # Undo the last edit: Ctrl+Z.
    @bindings.add("c-z", eager=True)
    def _undo(event):
        undo.call(event)

    return bindings


def restore_tty_on_exit(fd: int) -> None:
    """保存终端状态并在进程退出时恢复。"""
    try:
        import termios
    except ImportError:
        return  # Non-POSIX; prompt-toolkit manages its own restore there.
    try:
        cooked = termios.tcgetattr(fd)
    except (termios.error, ValueError, OSError):
        return

    def _restore() -> None:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, cooked)
        except (termios.error, ValueError, OSError):
            pass

    atexit.register(_restore)


def start_interactive_reader(
    input_queue: "queue.Queue[str | None]",
    *,
    first_prompt_default: str | None = None,
    line_handler: Callable[[str], bool] | None = None,
    on_close: Callable[[], None] | None = None,
    extra_help: str = "",
) -> threading.Thread:
    """启动交互输入界面并转发提交内容。"""
    if not sys.stdin.isatty():
        raise RuntimeError("--tui requires a TTY; stdin is not interactive.")

    # Capture the cooked terminal state now, before the daemon reader switches
    # it to raw mode, so it is restored even if that thread is killed mid-read.
    restore_tty_on_exit(sys.stdin.fileno())

    def _read() -> None:
        session = PromptSession(history=InMemoryHistory(), key_bindings=build_interactive_key_bindings(), style=Style.from_dict({"prompt": "ansicyan bold"}))
        # Strip trailing newlines so the cursor lands at the end of the
        # pre-filled text, not on an empty line below it.
        pending_default = (first_prompt_default or "").rstrip("\n")
        try:
            with patch_stdout(raw=True):
                with _route_console_logs_to_current_stdout():
                    while True:
                        try:
                            line = session.prompt([("class:prompt", "you> ")], default=pending_default or "", handle_sigint=False)
                        except (EOFError, KeyboardInterrupt):
                            break
                        if handle_local_command(line, extra_help=extra_help):
                            continue
                        if line_handler is not None and line_handler(line):
                            continue
                        input_queue.put(line)
                        pending_default = None
                        if line.strip().lower() in quit_tokens:
                            break
        finally:
            if on_close is not None:
                on_close()
            input_queue.put(None)

    input_thread = threading.Thread(target=_read, name="interactive-input", daemon=True)
    input_thread.start()
    return input_thread


def next_user_line(input_queue: "queue.Queue[str | None]") -> str | None:
    """等待队列中的下一条有效用户输入。"""
    while True:
        line = input_queue.get()
        if line is None:
            return None
        line = line.strip()
        if line.lower() in quit_tokens:
            return None
        if line:
            return line


def initial_user_message(input_queue: "queue.Queue[str | None]") -> str | None:
    """等待交互会话的首条用户消息。"""
    while True:
        line = input_queue.get()
        if line is None:
            return None
        line = line.strip()
        if line.lower() in quit_tokens:
            return None
        if line:
            return line


def start_first_prompt_resolver(input_queue: "queue.Queue[str | None]") -> Callable[[], str | None]:
    """在后台线程读取首条用户消息。"""
    holder: dict[str, str | None] = {}

    def _resolve() -> None:
        holder["message"] = initial_user_message(input_queue)

    thread = threading.Thread(target=_resolve, name="first-prompt", daemon=True)
    thread.start()

    def _await() -> str | None:
        thread.join()
        return holder.get("message")

    return _await
