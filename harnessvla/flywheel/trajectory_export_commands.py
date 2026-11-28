# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""harnessvla-flywheel 命令入口，控制轨迹数据导出。"""

import argparse
from pathlib import Path
from harnessvla.utils.run_logging import get_logger

logger = get_logger("flywheel")


def _parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(
        prog="harnessvla-flywheel",
        description=(
            "Export successful VLA trajectory segments as per-step training data. Robot type is read from task records; export each robot separately."
        ),
    )
    argument_parser.add_argument("--vla", action="store_true", help="Export only VLA training data. This is the default when omitted.")
    argument_parser.add_argument("--input-root", type=Path, required=True, help="One trajectory directory or a directory containing trajectory runs.")
    argument_parser.add_argument("--output-dir", type=Path, required=True, help="New output directory for the training dataset and report.json.")
    argument_parser.add_argument(
        "--pattern",
        default="*",
        help="Glob for child directories to search recursively (default: *). Ignored when input-root contains task.json. Quote shell wildcards.",
    )
    argument_parser.add_argument(
        "--horizon", type=int, default=10, help="Positive window length used only for report counts (default: 10). Exported frames and tails are unchanged."
    )
    argument_parser.add_argument(
        "--repo-id", default="harnessvla/vla-sft", help="Local LeRobot dataset identifier (default: harnessvla/vla-sft). Does not upload data."
    )
    argument_parser.add_argument(
        "--image-writer-threads", type=int, default=0, help="Image-writing threads shared by all cameras; 0 writes synchronously (default: 0)."
    )
    return argument_parser


def main() -> int:
    """导出轨迹并显示数量和输出路径。"""
    command_line_options = _parser().parse_args()
    try:
        from harnessvla.flywheel.export_trajectory_dataset import export_dataset

        report = export_dataset(
            command_line_options.input_root,
            command_line_options.output_dir,
            pattern=command_line_options.pattern,
            horizon=command_line_options.horizon,
            repo_id=command_line_options.repo_id,
            image_writer_threads=command_line_options.image_writer_threads,
        )
    except ModuleNotFoundError as exception:
        if exception.name != "lerobot":
            raise
        logger.error('LeRobot is required. Install it with: uv pip install -e ".[flywheel]"')
        return 1
    except (OSError, ValueError) as exception:
        logger.error("%s", exception)
        return 1

    output = Path(report["output_dir"])
    print(f"Trajectories: {report['trajectory_count']}")
    print(f"Exported trajectories: {report['exported_trajectory_count']}")
    print(f"Segments: {report['episode_counts']['train']}")
    print(f"Frames: {report['frame_counts']['train']}")
    print(f"Complete windows (horizon={report['horizon']}): {report['window_counts']['train']}")
    if report["frame_counts"]["train"]:
        print(f"Dataset: {output / report['dataset_paths']['train']}")
    else:
        logger.warning("No training frames exported; see report.json for exclusions.")
    print(f"Report: {output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
