# Copyright 2026 The HarnessVLA Authors.
# SPDX-License-Identifier: Apache-2.0
"""通过框架的工具调度器检查一次关节读数。"""

import argparse
from contextlib import closing
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.environment_runtime.discover_robot_environments import get_robot_spec, get_toolkit


def main() -> int:
    """调用已注册的只读工具并打印结果。"""
    spec = get_robot_spec("my_arm")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir")
    spec.add_cli_args(parser, False)
    args = parser.parse_args()
    config = spec.parse_config(args)
    events = NullDashboardEventSink()
    _, runtime = spec.init_runtime(args, config.output_dir, events, None)
    with closing(get_toolkit("my_arm", runtime_kwargs=runtime, dashboard_events=events, config=config)) as toolkit:
        result = toolkit.execute_tool("read_joint_position", {})
        print(result.to_text())
        return int(result.is_error)


if __name__ == "__main__":
    raise SystemExit(main())
