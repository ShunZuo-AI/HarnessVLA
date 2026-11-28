# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""加载 Molmo 视觉定位模型，解析模型输出并提供定位 RPC。"""

from __future__ import annotations
import argparse
import base64
import io
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Literal
from PIL import Image
from harnessvla.utils.rpc import RpcFacade
from harnessvla.utils.run_logging import get_logger

logger = get_logger("molmo_server")

#: Molmo2 writes ``point-id x y`` triples, optionally preceded by an image ID;
#: x and y are thousandths zero-padded to three digits.
COORDS = re.compile(r"<(?:point|points)\b[^>]*\bcoords=[\"']([^\"']+)[\"']", re.I)
POINT = re.compile(r"[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
single_point = re.compile(r"(?:1[ \t]+)?[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")


def identity_prompt(query: str | None, *, isolated: bool = False) -> str:
    """使用同一模型核对候选目标及其上下文。"""
    if query is None and not isolated:
        return (
            "Read the visible packaging. What product is it? Give its product name "
            "and any brand or words you can make out. Use only this image. "
            "If the product cannot be identified, answer unknown."
        )
    if query is None:
        return (
            "What object is shown on the gray background? Give its specific common name "
            "in one short noun phrase. If its identity cannot be seen, answer unknown."
        )
    if isolated:
        return (
            f"Look at the isolated object on the gray background. Can you visually identify it as {query}? "
            "Answer yes only if the visible appearance identifies the target. If it is a different "
            "object, too blurry, or ambiguous, answer no. Answer yes or no."
        )
    return (
        "The left image isolates a measured surface. The right shows the same "
        f"surface with its surroundings. Is this surface part of {query}? "
        "Use visible shape, color and context. Answer yes or no."
    )


def parse_point(answer: str, *, require_single: bool = False) -> tuple[float, float] | None:
    """解析 Molmo2 原生坐标，可限定单个目标。"""
    coords = list(COORDS.finditer(answer))
    if not coords or (require_single and len(coords) != 1):
        return None
    point = single_point.fullmatch(coords[0].group(1).strip()) if require_single else POINT.search(coords[0].group(1))
    if point is None:
        return None
    x, y = float(point.group(1)), float(point.group(2))
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return x, y


@dataclass
class MolmoResult:
    """返回至多一个像素坐标的响应。"""

    point_xy: list[float] | None = None
    answer: str | None = None
    image_size: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class MolmoFacade(RpcFacade):
    """通过 RPC 提供本地 Molmo 定位能力。"""

    def __init__(self, checkpoint: str) -> None:
        super().__init__()
        self._load(checkpoint)
        self.register_rpc_methods()

    def _load(self, checkpoint: str) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exception:
            raise RuntimeError('local Molmo dependencies are missing; install HarnessVLA with `pip install -e ".[molmo]"`') from exception

        if not torch.cuda.is_available():
            raise RuntimeError("local Molmo requires a CUDA-capable GPU")
        processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
        self._torch = torch
        self._model = model
        self._processor = processor
        self._lock = threading.Lock()

    def register_rpc_methods(self) -> None:
        self._rpc["molmo.ground"] = self.ground
        self._readonly_methods.add("molmo.ground")
        self._rpc["molmo.verify"] = self.verify
        self._readonly_methods.add("molmo.verify")

    def _ground_bytes(self, image_bytes: bytes, prompt: str, *, require_single: bool) -> MolmoResult:
        """使用已加载模型执行一次视觉定位。"""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = image.size
        answer = self._generate(image, prompt, 48)
        normalized = parse_point(answer, require_single=require_single)
        point = None
        if normalized is not None:
            x, y = normalized
            point = [x / 1000 * width, y / 1000 * height]
            if require_single:
                point = [min(width - 1, point[0]), min(height - 1, point[1])]
        return MolmoResult(point_xy=point, answer=answer, image_size=[width, height])

    def _generate(self, image, prompt, tokens, *, skip_special_tokens=False):
        inputs = self._processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image", "image": image}]}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {key: value.to(self._model.device) for key, value in inputs.items()}
        with self._lock, self._torch.inference_mode():
            generated = self._model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        return self._processor.tokenizer.decode(generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=skip_special_tokens)

    def verify(self, image_base64: str, query: str | None, *, isolated: bool = False) -> dict[str, str]:
        """使用已加载模型识别候选目标。"""
        if query is not None and (not isinstance(query, str) or not query.strip()):
            raise ValueError("verification requires a nonempty target")
        image = Image.open(io.BytesIO(base64.b64decode(image_base64, validate=True))).convert("RGB")
        return {
            "answer": self._generate(
                image, identity_prompt(query, isolated=isolated), 32 if query is None and not isolated else 20 if query is None else 8, skip_special_tokens=True
            )
        }

    def ground(self, image_base64: str, query: str, *, point_mode: Literal["manipulation", "native"] = "manipulation") -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ground requires a non-empty query")
        query = query.strip()
        if point_mode == "manipulation":
            prompt = (
                f"Point to {query} in this robot camera image. Choose the final "
                "safe manipulation point yourself, on visible object surface and "
                "away from edges. Return one point only."
            )
            require_single = False
        elif point_mode == "native":
            prompt = f"Point to {query.rstrip('.')}."
            require_single = True
        else:
            raise ValueError("point_mode must be manipulation or native")
        if not isinstance(image_base64, str):
            raise ValueError("image_base64 must be a string")

        image_bytes = base64.b64decode(image_base64, validate=True)
        if not image_bytes:
            raise ValueError("image_base64 is empty")
        return self._ground_bytes(image_bytes, prompt, require_single=require_single).to_dict()


def build_argument_parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(description="HarnessVLA local Molmo server")
    argument_parser.add_argument("--transport", choices=["socket", "http"], default="http")
    argument_parser.add_argument("--host", default="127.0.0.1")
    argument_parser.add_argument("--port", type=int, default=8115)
    argument_parser.add_argument("--cuda-device", type=int, default=None, help="GPU device exposed through CUDA_VISIBLE_DEVICES.")
    argument_parser.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    return argument_parser


def main() -> None:
    """加载 Molmo 并运行服务。"""
    command_line_options = build_argument_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if command_line_options.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(command_line_options.cuda_device)
    checkpoint = os.environ.get("MOLMO_CHECKPOINT_PATH")
    if not checkpoint:
        raise RuntimeError("MOLMO_CHECKPOINT_PATH is not set; export the path to the Molmo weights before starting HarnessVLA")
    facade = MolmoFacade(checkpoint)
    facade.serve(
        transport=command_line_options.transport, host=command_line_options.host, port=command_line_options.port, parent_watch=command_line_options.parent_watch
    )


if __name__ == "__main__":
    main()
