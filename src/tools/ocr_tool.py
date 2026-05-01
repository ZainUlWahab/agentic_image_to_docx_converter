"""
OCR tool — wraps LightOnOCR-1B-1025 with tunable parameters the agent can pick.

The agent passes max_new_tokens (and optionally a prompt hint) into run_ocr().
The model is loaded lazily and cached in a module-level singleton so that
re-runs / retries within one session don't re-download or re-allocate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from PIL import Image
from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor


@dataclass(frozen=True)
class OCRResult:
    text: str
    device: str
    max_new_tokens: int


_engine_cache: dict[str, "_Engine"] = {}


class _Engine:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = LightOnOcrProcessor.from_pretrained(model_id)
        self.model = LightOnOcrForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def infer(self, image: Image.Image, max_new_tokens: int) -> str:
        conversation = [{"role": "user", "content": [{"type": "image", "image": image}]}]
        inputs = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {
            k: v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device)
            for k, v in inputs.items()
        }
        out_ids = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens))
        gen = out_ids[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(gen, skip_special_tokens=True).strip()


def _get_engine(model_id: str) -> _Engine:
    if model_id not in _engine_cache:
        _engine_cache[model_id] = _Engine(model_id)
    return _engine_cache[model_id]


def run_ocr(
    image: Image.Image,
    max_new_tokens: int = 1024,
    model_id: str = "lightonai/LightOnOCR-1B-1025",
) -> OCRResult:
    """Run OCR with tunable token budget."""
    engine = _get_engine(model_id)
    text = engine.infer(image, max_new_tokens=max_new_tokens)
    return OCRResult(text=text, device=engine.device, max_new_tokens=max_new_tokens)


def is_gpu_available() -> bool:
    return torch.cuda.is_available()
