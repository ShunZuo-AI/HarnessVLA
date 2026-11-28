# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为 Flash 回放不同阶段生成视觉定位查询文本。"""

PROMPTS = {
    # Opening survey from the fixed camera.
    "survey": "{object}",
    # Close refinement from the wrist camera with the arm above the object.
    "refine": "the center of the {object} directly below the gripper",
    # Object currently held by the gripper.
    "held": "the body of the {object} held in the gripper",
}


def build(situation: str, obj: str) -> str:
    prompt_template = PROMPTS[situation]
    return prompt_template.format(object=obj)
