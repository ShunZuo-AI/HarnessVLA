# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证APX 模型的实际推理。

Opt-in APXInf component and public-CLI policy-chain checks on LIBERO-PRO."""

import os
import sys
from collections.abc import Iterator
from pathlib import Path
import numpy as np
import pytest
from harnessvla.robots.components.pi05_vla_client import Pi05VLAClient
from harnessvla.utils.manage_background_processes import ProcessDaemon, pick_free_port
from harnessvla.utils.rpc import make_rpc_client, wait_for_ready
from tests.e2e_tests.environment_test_helpers import ScriptedToolCall, array_summary, publish_check, require_array, run_scripted_policy_chain
from tests.e2e_tests.libero.libero_test_scenario import LiberoScenario

pytestmark = pytest.mark.skipif(
    os.environ.get("HARNESSVLA_RUN_APXINF_INTEGRATION") != "1", reason="set HARNESSVLA_RUN_APXINF_INTEGRATION=1 with APXInf GPU resources"
)


@pytest.fixture(scope="module")
def apxinf_endpoint(libero_scenario: LiberoScenario) -> Iterator[str]:
    if libero_scenario.variant != "pro":
        pytest.skip("APXInf integration uses LIBERO-PRO")
    model_path = os.environ["APXINF_MODEL_PATH"]
    output = libero_scenario.output_dir / "apxinf"
    output.mkdir(parents=True, exist_ok=True)
    port = pick_free_port()
    command = [
        os.environ.get("APXINF_PYTHON", sys.executable),
        "-m",
        "harnessvla.robots.components.apxinf_vla_server",
        "--embodiment",
        "libero",
        "--model-path",
        model_path,
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parent-watch",
    ]
    for variable, flag in (("APXINF_NORM_STATS_PATH", "--norm-stats-path"), ("APXINF_TOKENIZER_PATH", "--tokenizer-path")):
        if os.environ.get(variable):
            command.extend([flag, os.environ[variable]])
    daemon = ProcessDaemon("apxinf_vla", command, log_path=str(output / "server.log"))
    endpoint = f"http://127.0.0.1:{port}"
    rpc_client = make_rpc_client(endpoint)
    try:
        daemon.start()
        wait_for_ready(rpc_client, daemon=daemon, timeout_s=300)
        yield endpoint
    finally:
        rpc_client.close()
        daemon.stop()
        assert daemon.poll() == 0, "APXInf did not exit cleanly through parent-watch"


def test_apxinf_component(apxinf_endpoint: str, libero_scenario: LiberoScenario):
    observation, _ = libero_scenario.environment
    rpc_client = make_rpc_client(apxinf_endpoint)
    try:
        pi05_vlaclient = Pi05VLAClient(rpc_client, embodiment="libero")
        actions = require_array(pi05_vlaclient.predict(observation), "APXInf actions", ndim=2, last_dim=7, dtype=np.float32)
        assert actions.shape == (5, 7)
        assert pi05_vlaclient.status() == {"action_chunk": 5}
        publish_check("apxinf_component", {"status": "passed", "actions": array_summary(actions)})
    finally:
        rpc_client.close()


def test_apxinf_policy_chain(apxinf_endpoint: str, libero_scenario: LiberoScenario):
    args = libero_scenario.args
    output = libero_scenario.output_dir / "apxinf-policy-chain"
    policy_chain_result = run_scripted_policy_chain(
        robot="libero",
        robot_argv=[
            "--suite",
            args.suite,
            "--task",
            str(args.task),
            "--seed",
            str(args.seed),
            "--libero-type",
            args.libero_type,
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--cuda-device",
            str(args.cuda_device),
            "--vla-endpoint",
            apxinf_endpoint,
        ],
        output_dir=output,
        action=ScriptedToolCall("pi0_doubled", {"prompt": "perform one bounded action chunk for the current task", "max_chunks": 1}),
        action_count_field="chunks_used",
    )
    # The borrowed endpoint must survive cleanup of the CLI-owned environment.
    rpc_client = make_rpc_client(apxinf_endpoint)
    try:
        wait_for_ready(rpc_client, timeout_s=5)
    finally:
        rpc_client.close()
    assert list(Path(output).rglob("*.png")), "no observation images recorded"
    publish_check("apxinf_policy_chain", policy_chain_result)
