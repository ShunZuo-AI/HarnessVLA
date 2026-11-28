# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证命令行参数与执行入口。"""

import json
import shutil
import sys
import threading
import pytest
from harnessvla.flywheel.export_trajectory_dataset import load_dataset
from harnessvla.flywheel.trajectory_export_commands import main

pytest.importorskip("lerobot")


def test_cli_exports_images_with_requested_threads(trajectory, tmp_path, monkeypatch):
    from lerobot.datasets import image_writer

    image_writers = set()
    write_image = image_writer.write_image

    def record_writer(image, path):
        image_writers.add(threading.current_thread())
        write_image(image, path)

    monkeypatch.setattr(image_writer, "write_image", record_writer)
    output = tmp_path / "export"
    monkeypatch.setattr(
        sys, "argv", ["harnessvla-flywheel", "--vla", "--input-root", str(trajectory["root"]), "--output-dir", str(output), "--image-writer-threads", "4"]
    )
    assert main() == 0
    assert len(load_dataset(output)) == 6
    assert image_writers
    assert threading.current_thread() not in image_writers
    assert all(not writer.is_alive() for writer in image_writers)


def test_cli_unsupported_format_aborts_without_partial_export(trajectory, tmp_path, monkeypatch, caplog):
    jobs = tmp_path / "jobs"
    shutil.copytree(trajectory["root"], jobs / "first")
    second = shutil.copytree(trajectory["root"], jobs / "second")
    actions = trajectory["actions"]
    actions[1]["action"]["format"] = "unsupported.action"
    (second / "actions.jsonl").write_text("".join(json.dumps(action) + "\n" for action in actions))
    output = tmp_path / "export"
    monkeypatch.setattr(sys, "argv", ["harnessvla-flywheel", "--input-root", str(jobs), "--output-dir", str(output)])
    assert main() == 1
    assert "unsupported.action" in caplog.text
    assert str(second) in caplog.text
    assert actions[1]["action_id"] in caplog.text
    assert not output.exists()
    assert not list(tmp_path.glob(".export-*"))
