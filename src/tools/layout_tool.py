"""
Layout analysis tool with tunable thresholds the agent can override.

The agent picks bold_density / italic_angle_min / italic_angle_max thresholds
based on image profile (e.g., for very high-contrast scans, raise bold_density).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Tuple

import cv2
import numpy as np
from PIL import Image

Alignment = Literal["left", "center", "right"]


@dataclass(frozen=True)
class LayoutThresholds:
    bold_density: float = 0.18
    italic_angle_min: float = 10.0
    italic_angle_max: float = 25.0
    center_margin_diff: float = 0.08
    right_margin_max: float = 0.06
    right_left_margin_min: float = 0.18


@dataclass(frozen=True)
class LineStyle:
    bold: bool
    italic: bool
    alignment: Alignment


@dataclass(frozen=True)
class LineBox:
    x: int
    y: int
    w: int
    h: int
    style: LineStyle


@dataclass(frozen=True)
class LayoutAnalysis:
    width: int
    height: int
    lines: List[LineBox] = field(default_factory=list)


def _binarize(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )


def _find_line_boxes(binary_inv: np.ndarray) -> List[Tuple[int, int, int, int]]:
    h, w = binary_inv.shape[:2]
    kernel_w = max(20, w // 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    merged = cv2.dilate(binary_inv, kernel, iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < w * 0.08 or bh < 8:
            continue
        boxes.append((x, y, bw, bh))
    boxes.sort(key=lambda b: (b[1], b[0]))

    out: List[Tuple[int, int, int, int]] = []
    for x, y, bw, bh in boxes:
        if not out:
            out.append((x, y, bw, bh))
            continue
        px, py, pw, ph = out[-1]
        same_row = abs((y + bh // 2) - (py + ph // 2)) < max(10, int(0.35 * max(bh, ph)))
        close = (x - (px + pw)) < 20
        if same_row and close:
            nx, ny = min(px, x), min(py, y)
            nx2, ny2 = max(px + pw, x + bw), max(py + ph, y + bh)
            out[-1] = (nx, ny, nx2 - nx, ny2 - ny)
        else:
            out.append((x, y, bw, bh))
    return out


def _alignment(box: Tuple[int, int, int, int], page_w: int, t: LayoutThresholds) -> Alignment:
    x, _, bw, _ = box
    left = x / max(1, page_w)
    right = (page_w - (x + bw)) / max(1, page_w)
    if abs(left - right) < t.center_margin_diff and left > 0.10 and right > 0.10:
        return "center"
    if right < t.right_margin_max and left > t.right_left_margin_min:
        return "right"
    return "left"


def _bold(crop_inv: np.ndarray, t: LayoutThresholds) -> bool:
    return float(np.mean(crop_inv > 0)) > t.bold_density


def _italic(gray_crop: np.ndarray, t: LayoutThresholds) -> bool:
    edges = cv2.Canny(gray_crop, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=60, minLineLength=20, maxLineGap=8
    )
    if lines is None:
        return False
    angles = []
    for (x1, y1, x2, y2) in lines[:, 0]:
        if x2 - x1 == 0:
            continue
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if -40 <= angle <= 40:
            angles.append(angle)
    if len(angles) < 6:
        return False
    median = float(np.median(angles))
    return t.italic_angle_min <= abs(median) <= t.italic_angle_max


def run_layout(image: Image.Image, thresholds: LayoutThresholds | None = None) -> LayoutAnalysis:
    """Detect line boxes and infer per-line bold/italic/alignment using the given thresholds."""
    t = thresholds or LayoutThresholds()
    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bin_inv = _binarize(gray)
    boxes = _find_line_boxes(bin_inv)

    lines: List[LineBox] = []
    for (x, y, bw, bh) in boxes:
        crop_bin = bin_inv[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
        crop_gray = gray[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
        lines.append(
            LineBox(
                x=int(x), y=int(y), w=int(bw), h=int(bh),
                style=LineStyle(
                    bold=_bold(crop_bin, t),
                    italic=_italic(crop_gray, t),
                    alignment=_alignment((x, y, bw, bh), w, t),
                ),
            )
        )
    return LayoutAnalysis(width=int(w), height=int(h), lines=lines)
