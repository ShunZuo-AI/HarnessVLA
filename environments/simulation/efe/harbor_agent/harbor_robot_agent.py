# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将 HarnessVLA 实现为 Harbor 可安装并调用的 EFE Agent。"""

from __future__ import annotations
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage
from environments.simulation.efe.harbor_agent.agent_execution_limits import is_budget_stop, sandbox_choices

# 连接与规划预算需给 Harbor 强制退出前的工具清理和结果保存留出余量。
timeout_margin_s = 30
default_connect_timeout_s = 60
# Fallback planner budget for trials whose Harbor timeout cannot be detected.
default_timeout_s = 3500


class HarnessVLAEfeAgent(BaseInstalledAgent):
    """在 Harbor 隔离代理容器中构建并安装 HarnessVLA。"""

    def __init__(
        self,
        logs_dir: Path,
        *,
        source_root: str | None = None,
        workdir: str = "/app",
        timeout_s: int | None = None,
        agent_timeout_s: int | None = None,
        connect_timeout_s: float = default_connect_timeout_s,
        max_turns: int = 200,
        reasoning_effort: str = "none",
        memory_source: str | None = None,
        skills: bool = True,
        sandbox: str = "read-only",
        **kwargs,
    ) -> None:
        """读取 Harbor 传入的 HarnessVLA 配置。"""
        super().__init__(logs_dir=logs_dir, **kwargs)
        if not self.model_name:
            raise ValueError("Supply a model with Harbor's --model option.")
        self.source_root = Path(source_root).expanduser().resolve() if source_root else Path(__file__).resolve().parents[4]
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")
        if agent_timeout_s is not None and agent_timeout_s <= 0:
            raise ValueError("agent_timeout_s must be positive.")
        if not math.isfinite(connect_timeout_s) or connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be positive.")
        if max_turns <= 0:
            raise ValueError("timeout_s and max_turns must be positive.")
        if sandbox not in sandbox_choices:
            raise ValueError(f"Unsupported Codex sandbox: {sandbox}")
        self.memory_source = Path(memory_source).expanduser().resolve() if memory_source else None
        if self.memory_source is not None and not self.memory_source.is_dir():
            raise FileNotFoundError(f"The memory corpus is not a directory: {self.memory_source}")
        self.workdir = workdir
        # 调用方须传入与 Harbor 相同的任务超时，保证结果保存早于强制退出。
        self.agent_timeout_s = agent_timeout_s
        # An explicit ``timeout_s`` caps the planner budget; an unset one lets
        # the detected Harbor budget decide how long the planner may run.
        self._timeout_s_is_explicit = timeout_s is not None
        if agent_timeout_s is not None:
            budget = agent_timeout_s - 2 * timeout_margin_s
            if budget <= 0:
                raise ValueError("agent_timeout_s is too small for one session.")
            timeout_s = budget if timeout_s is None else min(timeout_s, budget)
        self.timeout_s = default_timeout_s if timeout_s is None else timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.max_turns = max_turns
        self.reasoning_effort = reasoning_effort
        self.skills = bool(skills)
        self.sandbox = sandbox

    @staticmethod
    def name() -> str:
        """返回 Harbor 结果中记录的代理名称。"""
        return "harnessvla-efe"

    @property
    def exec_timeout_s(self) -> int:
        """计算早于 Harbor 强制退出的执行超时。"""
        if self.agent_timeout_s is not None:
            return max(1, self.agent_timeout_s - timeout_margin_s)
        return self.timeout_s + timeout_margin_s

    def _resolve_harbor_agent_timeout(self) -> int | None:
        """从本次试验配置中读取 Harbor 有效超时。"""
        trial_config_path = self.logs_dir.parent / "config.json"
        if not trial_config_path.is_file():
            return None

        with trial_config_path.open(encoding="utf-8") as file_handle:
            trial_config = json.load(file_handle)

        agent_config = trial_config.get("agent", {})
        timeout_s = agent_config.get("override_timeout_sec")
        if timeout_s is None:
            task_path = trial_config.get("task", {}).get("path")
            if not task_path:
                return None
            task_config_path = Path(task_path).expanduser() / "task.toml"
            if not task_config_path.is_file():
                return None
            with task_config_path.open("rb") as task_file:
                task_config = tomllib.load(task_file)
            timeout_s = task_config.get("agent", {}).get("timeout_sec")
        if timeout_s is None:
            return None

        max_timeout_s = agent_config.get("max_timeout_sec")
        multiplier = trial_config.get("agent_timeout_multiplier")
        if multiplier is None:
            multiplier = trial_config.get("timeout_multiplier", 1.0)
        resolved = min(float(timeout_s), float(max_timeout_s or float("inf")))
        return int(resolved * float(multiplier))

    def _resolve_task_name(self) -> str | None:
        """从本次运行配置中读取任务目录名称。"""
        trial_config_path = self.logs_dir.parent / "config.json"
        if not trial_config_path.is_file():
            return None

        with trial_config_path.open(encoding="utf-8") as file_handle:
            task_config = json.load(file_handle).get("task", {})
        task_path = task_config.get("path")
        if task_path:
            return Path(task_path).expanduser().name
        task_name = task_config.get("name")
        if task_name:
            # Registry names keep an ``org/name`` shape; the task is the last part.
            return str(task_name).rsplit("/", 1)[-1]
        return None

    def _apply_agent_timeout(self, agent_timeout_s: int) -> None:
        """为连接、规划和结果保存分配任务超时预算。"""
        if agent_timeout_s <= 2 * timeout_margin_s:
            raise ValueError("Harbor agent timeout is too small for one session.")
        self.agent_timeout_s = agent_timeout_s
        budget = agent_timeout_s - 2 * timeout_margin_s
        # A detected Harbor budget replaces the fallback default; an explicit
        # ``timeout_s`` still caps it.
        self.timeout_s = min(self.timeout_s, budget) if self._timeout_s_is_explicit else budget

    async def install(self, environment: BaseEnvironment) -> None:
        """从当前仓库构建并安装一个 wheel。"""
        for entry in ("pyproject.toml", "README.md", "LICENSE", "harnessvla", "environments"):
            if not (self.source_root / entry).exists():
                raise FileNotFoundError(f"HarnessVLA source is missing: {self.source_root / entry}")
        with tempfile.TemporaryDirectory(prefix="harnessvla-efe-") as temporary_dir:
            wheel_path = self._build_wheel(Path(temporary_dir))
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "harnessvla-wheel.json").write_text(
                json.dumps({"filename": wheel_path.name, "sha256": hashlib.sha256(wheel_path.read_bytes()).hexdigest()}) + "\n", encoding="utf-8"
            )
            await self.exec_as_root(environment, command="mkdir -p /opt/harnessvla-efe")
            await environment.upload_file(source_path=wheel_path, target_path=f"/opt/harnessvla-efe/{wheel_path.name}")
        await self.exec_as_root(
            environment,
            command=(
                "python3 -m venv /opt/harnessvla-efe/venv && "
                "/opt/harnessvla-efe/venv/bin/python -m pip install --no-cache-dir "
                "--disable-pip-version-check "
                f"/opt/harnessvla-efe/{shlex.quote(wheel_path.name)}"
            ),
            timeout_sec=900,
        )
        # 记录任务镜像实际安装的依赖版本，便于复现实验。
        frozen = await self.exec_as_root(environment, command="/opt/harnessvla-efe/venv/bin/python -m pip freeze --all")
        setup_dir = self.logs_dir / "setup"
        setup_dir.mkdir(parents=True, exist_ok=True)
        (setup_dir / "pip-freeze.txt").write_text(frozen.stdout or "", encoding="utf-8")
        if self.memory_source is not None:
            await self._upload_memory(environment)

    def _build_wheel(self, output_dir: Path) -> Path:
        """使用宿主机 uv 构建项目 wheel。"""
        uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError("uv is required to build the HarnessVLA wheel for the EFE adapter.")
        completed = subprocess.run([uv, "build", "--wheel", "--out-dir", str(output_dir), str(self.source_root)], capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"Could not build the HarnessVLA wheel: {detail}")
        wheels = sorted(output_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected one built wheel, found {[wheel.name for wheel in wheels]} in {output_dir}")
        return wheels[0]

    async def _upload_memory(self, environment: BaseEnvironment) -> None:
        """将宿主机记忆库暂存到试验日志目录。"""
        remote_dir = self.environment_logs_dir / "harnessvla"
        remote_root = remote_dir / "memory"
        remote_archive = remote_dir / "memory.tar.gz"
        # 按容器内代理的 UID/GID 设置暂存目录权限，支持非 root 用户解压和删除归档。
        identity = await self.exec_as_agent(environment, command="id -u; id -g")
        ids = (identity.stdout or "").split()
        if len(ids) != 2:
            raise RuntimeError(f"Cannot determine the agent user for the memory corpus: {identity.stdout!r}")
        owner = ":".join(ids)
        quoted_dir = shlex.quote(remote_dir.as_posix())
        await self.exec_as_root(environment, command=f"mkdir -p {quoted_dir} && chown -R {owner} {quoted_dir}")
        with tempfile.TemporaryDirectory(prefix="harnessvla-efe-memory-") as temporary_dir:
            archive_path = Path(temporary_dir) / "memory.tar.gz"
            with tarfile.open(archive_path, "w:gz") as file_handle:
                file_handle.add(self.memory_source, arcname=".", recursive=True)
            await environment.upload_file(source_path=archive_path, target_path=str(remote_archive))
        # 解压时不继承宿主机所有权，并在读取记忆前删除归档。
        await self.exec_as_agent(
            environment,
            command=(
                f"mkdir -p {shlex.quote(remote_root.as_posix())} && "
                f"tar -xzf {shlex.quote(str(remote_archive))} "
                f"--no-same-owner -C {shlex.quote(remote_root.as_posix())} && "
                f"rm -f {shlex.quote(str(remote_archive))}"
            ),
        )

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        """在任务容器中运行 HarnessVLA，由 Harbor 完成评测。"""
        if self.agent_timeout_s is None:
            resolved_timeout = self._resolve_harbor_agent_timeout()
            if resolved_timeout is not None:
                self._apply_agent_timeout(resolved_timeout)
        remote_output = self.environment_logs_dir / "harnessvla"
        remote_instruction = self.environment_logs_dir / "harnessvla-instruction.txt"
        connect_timeout_s = min(self.connect_timeout_s, max(1.0, self.timeout_s / 4))
        planner_timeout_s = self.timeout_s - math.ceil(connect_timeout_s)
        if planner_timeout_s <= 0:
            raise ValueError("timeout_s is too small for connection and planning.")
        with tempfile.TemporaryDirectory(prefix="harnessvla-efe-task-") as temporary_dir:
            instruction_path = Path(temporary_dir) / "instruction.txt"
            instruction_path.write_text(instruction, encoding="utf-8")
            await environment.upload_file(source_path=instruction_path, target_path=str(remote_instruction))
        model = self.model_name.removeprefix("openai/")
        arguments = [
            "/opt/harnessvla-efe/venv/bin/harnessvla",
            "--robot",
            "efe",
            "--planner",
            "codex",
            "--instruction-file",
            str(remote_instruction),
            "--workdir",
            self.workdir,
            "--output-dir",
            str(remote_output),
            "--model",
            model,
            "--planner-timeout-s",
            str(planner_timeout_s),
            "--memory-profile",
            "local",
            "--memory-dir",
            str(remote_output / "memory"),
            "--efe-connect-timeout-s",
            str(connect_timeout_s),
            "--efe-trial-timeout-s",
            str(self.timeout_s),
            "--max-turns",
            str(self.max_turns),
            "--reasoning-effort",
            self.reasoning_effort,
            "--codex-sandbox",
            self.sandbox,
        ]
        if not self.skills:
            arguments.append("--efe-no-skills")
        task_name = self._resolve_task_name()
        if task_name:
            arguments += ["--task-name", task_name]
        command = shlex.join(arguments)
        forwarded = {
            name: os.environ[name]
            for name in (
                "OPENAI_API_KEY",
                "CODEX_API_KEY",
                "CODEX_BASE_URL",
                "OPENAI_BASE_URL",
                "CODEX_MODEL_CONTEXT_WINDOW",
                "CODEX_AUTO_COMPACT_TOKEN_LIMIT",
                "CODEX_SERVICE_TIER",
            )
            if name in os.environ
        }
        forwarded.update(self._extra_env)
        forwarded["CODEX_HOME"] = str(remote_output / "codex-home")
        if "CODEX_API_KEY" not in forwarded and "OPENAI_API_KEY" in forwarded:
            forwarded["CODEX_API_KEY"] = forwarded["OPENAI_API_KEY"]
        if "CODEX_API_KEY" in forwarded:
            forwarded["OPENAI_API_KEY"] = forwarded["CODEX_API_KEY"]
        if "CODEX_BASE_URL" not in forwarded and "OPENAI_BASE_URL" in forwarded:
            forwarded["CODEX_BASE_URL"] = forwarded["OPENAI_BASE_URL"]
        try:
            await self.exec_as_agent(environment, command=command, cwd=self.workdir, env=forwarded, timeout_sec=self.exec_timeout_s)
        except Exception:
            if self._transcript_reports_budget_stop(self.logs_dir / "harnessvla"):
                self.logger.info("EFE planner used its time budget; Harbor will grade the episode.")
                return
            raise

    @staticmethod
    def _transcript_reports_budget_stop(output_dir: Path) -> bool:
        """判断 CLI 对话记录是否包含预期超时结束。"""
        for transcript_path in sorted(output_dir.glob("transcript_*.json")):
            try:
                transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(transcript, dict):
                continue
            if is_budget_stop(transcript.get("error")):
                return True
        return False

    @staticmethod
    def _recover_usage(output_dir: Path) -> tuple[dict[str, int], str] | None:
        """汇总会话最后一次用量事件，区分缺失与零用量。"""
        totals = {"total_input_tokens": 0, "total_cached_input_tokens": 0, "total_output_tokens": 0}
        sources: list[str] = []
        observed = False
        for stream_path in sorted(output_dir.rglob("codex*.stream.jsonl")):
            last: dict[str, int | None] | None = None
            with stream_path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("method") != "thread/tokenUsage/updated":
                        continue
                    payload = event.get("payload")
                    token_usage = payload.get("token_usage") if isinstance(payload, dict) else None
                    total = token_usage.get("total") if isinstance(token_usage, dict) else None
                    if isinstance(total, dict):
                        last = total
            if last is None:
                continue
            values = {
                "total_input_tokens": last.get("input_tokens"),
                "total_cached_input_tokens": last.get("cached_input_tokens"),
                "total_output_tokens": last.get("output_tokens"),
            }
            if not any(value for value in values.values()):
                continue
            observed = True
            sources.append(stream_path.relative_to(output_dir).as_posix())
            for key, value in values.items():
                totals[key] += int(value or 0)
        if not observed:
            return None
        return totals, ",".join(sources)

    def populate_context_post_run(self, context: AgentContext) -> None:
        """日志同步后读取实测词元总量，未观测时保留 None。"""
        output_dir = self.logs_dir / "harnessvla"
        stats: dict[str, object] = {}
        for transcript_path in sorted(output_dir.glob("transcript_*.json")):
            try:
                transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.logger.warning("The HarnessVLA transcript is incomplete: %s", transcript_path)
                continue
            if not isinstance(transcript, dict):
                self.logger.warning("The HarnessVLA transcript is not a JSON object: %s", transcript_path)
                continue
            reported = transcript.get("stats")
            if isinstance(reported, dict):
                stats = reported
                break
            self.logger.warning("The HarnessVLA transcript has no stats object: %s", transcript_path)
        if stats.get("usage_observed") is not True:
            recovered = self._recover_usage(output_dir)
            if recovered is None:
                return
            stats, source_name = recovered
            (output_dir / "usage-recovery.json").write_text(json.dumps({"complete": False, "source": source_name, "stats": stats}) + "\n", encoding="utf-8")
        context.n_input_tokens = stats.get("total_input_tokens")
        context.n_cache_tokens = stats.get("total_cached_input_tokens")
        context.n_output_tokens = stats.get("total_output_tokens")
        if context.n_input_tokens is not None:
            context.model_usage = {
                self.model_name: ModelUsage(
                    n_input_tokens=context.n_input_tokens, n_cache_tokens=context.n_cache_tokens, n_output_tokens=context.n_output_tokens
                )
            }
