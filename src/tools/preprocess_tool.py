"""
Preprocess tool — three named variants the agent can choose between.

Variants:
  - "light":      Minimal cleanup. For already-clean digital screenshots.
  - "standard":   CLAHE + denoise + adaptive threshold + deskew + 2x upscale.
  - "aggressive": Stronger denoise, larger upscale, harder threshold. For scans / phone photos.

The agent's planner picks the variant based on perception metrics; on retry it can
escalate (light -> standard -> aggressive).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image

PreprocessVariant = Literal["light", "standard", "aggressive"]


@dataclass(frozen=True)
class PreprocessResult:
    image: Image.Image
    variant: PreprocessVariant
    applied_steps: list[str]


def _load(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return img


def _to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr)


def _deskew(binary: np.ndarray) -> np.ndarray:
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) == 0:
        return binary
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) <= 0.5:
        return binary
    h, w = binary.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def run_preprocess(image_path: str, variant: PreprocessVariant = "standard") -> PreprocessResult:
    """Apply the chosen preprocessing variant. Returns a PIL image plus the audit trail."""
    bgr = _load(image_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    steps: list[str] = ["grayscale"]

    if variant == "light":
        # Minimal: just upscale a touch for OCR clarity.
        out = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        steps.append("resize_1.5x")
        return PreprocessResult(image=_to_pil(out), variant=variant, applied_steps=steps)

    if variant == "standard":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        steps.append("clahe")
        gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        steps.append("denoise_h10")
        thr = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        steps.append("adaptive_threshold")
        thr = _deskew(thr)
        steps.append("deskew")
        out = cv2.resize(thr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        steps.append("resize_2x")
        return PreprocessResult(image=_to_pil(out), variant=variant, applied_steps=steps)

    # aggressive
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    steps.append("clahe_strong")
    gray = cv2.fastNlMeansDenoising(gray, None, 18, 7, 21)
    steps.append("denoise_h18")
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4
    )
    steps.append("adaptive_threshold_strong")
    thr = _deskew(thr)
    steps.append("deskew")
    out = cv2.resize(thr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    steps.append("resize_2.5x")
    return PreprocessResult(image=_to_pil(out), variant=variant, applied_steps=steps)
