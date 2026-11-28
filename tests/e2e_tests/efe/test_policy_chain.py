# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过实际服务验证公开 CLI 到动作执行、记录和退出的完整链路。"""

from __future__ import annotations
import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit
import pytest
from environments.simulation.efe.harbor_agent.agent_execution_limits import is_budget_stop

# 非交互运行需预先接受 verifier 环境变量转发，避免等待输入。
host_env_confirm_flag = "--yes"


@pytest.fixture
def harbor_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    task_value = os.environ.get("HARNESSVLA_EFE_TASK_PATH")
    if not task_value:
        pytest.skip("Set HARNESSVLA_EFE_TASK_PATH to opt in to the Docker/Harbor task.")
    model = os.environ.get("HARNESSVLA_EFE_MODEL")
    if not model:
        pytest.fail("Set HARNESSVLA_EFE_MODEL for the opted-in Harbor task.")
    task_path = Path(task_value).expanduser().resolve(strict=True)
    if not (task_path / "task.toml").is_file():
        pytest.fail(f"Select one Harbor task directory with task.toml: {task_path}")
    harbor_cli = shutil.which("harbor")
    docker_cli = shutil.which("docker")
    if not harbor_cli or not docker_cli:
        pytest.fail("The opted-in task requires Harbor CLI and Docker on PATH.")
    repo_root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(repo_root), os.environ.get("PYTHONPATH")))))
    importlib.import_module("environments.simulation.efe.harbor_agent.harbor_robot_agent").HarnessVLAEfeAgent
    subprocess.run([docker_cli, "info"], capture_output=True, text=True, check=True, timeout=30)
    harbor_arguments = [
        harbor_cli,
        "run",
        "--path",
        str(task_path),
        "-a",
        "environments.simulation.efe.harbor_agent.harbor_robot_agent:HarnessVLAEfeAgent",
        "--model",
        model,
        "-e",
        "docker",
        "--n-attempts",
        "1",
        "--n-concurrent",
        "1",
        "--jobs-dir",
        str(tmp_path / "jobs"),
        "--job-name",
        "harnessvla-efe-smoke",
        host_env_confirm_flag,
    ]
    # 自定义模型端点必须加入 EFE 网络白名单。
    agent_host = custom_agent_host()
    if agent_host is not None:
        harbor_arguments.extend(["--allow-agent-host", agent_host])
    return harbor_arguments


def custom_agent_host() -> str | None:
    """返回自定义 Codex 端点需加入白名单的主机。"""
    for name in ("CODEX_BASE_URL", "OPENAI_BASE_URL"):
        value = os.environ.get(name)
        if not value:
            continue
        host = urlsplit(value).hostname
        if host:
            return host
    return None


@pytest.mark.timeout(14400)
def test_harbor_task_records_agent_session_and_verifier_result(tmp_path: Path, harbor_command: list[str]) -> None:
    job_dir = tmp_path / "jobs" / "harnessvla-efe-smoke"

    completed = subprocess.run(harbor_command, cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=14300)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (job_dir / "result.json").is_file(), completed.stdout + completed.stderr
    assert len(list(job_dir.glob("*/result.json"))) == 1
    assert json.loads(next(job_dir.glob("*/result.json")).read_text())["exception_info"] is None
    assert isinstance(json.loads(next(job_dir.glob("*/result.json")).read_text())["verifier_result"]["rewards"], dict)
    efe_result_path = next(job_dir.glob("*/agent/**/efe-result.json"))
    transcript_path = next(job_dir.glob("*/agent/**/transcript_*.json"))
    efe_result = json.loads(efe_result_path.read_text())
    transcript = json.loads(transcript_path.read_text())
    # A trial that exhausts the planner's time budget is still graded, so the
    # recorded error may name that budget instead of a failure.
    assert efe_result["agent_error"] is None or is_budget_stop(efe_result["agent_error"])
    assert transcript["error"] is None or is_budget_stop(transcript["error"])
    assert "reward" not in efe_result
    assert len(list(job_dir.glob("*/agent/**/efe-result.json"))) == 1
    assert len(list(job_dir.glob("*/agent/**/transcript_*.json"))) == 1
    assert len(list(job_dir.glob("*/agent/**/codex_*.txt.stream.jsonl"))) == 1
