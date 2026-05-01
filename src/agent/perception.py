"""
Perception module — extracts a deterministic ImageProfile from the raw upload.

This is the agent's 'eyes'. It produces structured features the planner uses
to choose a strategy and the memory layer uses for kNN recall of similar
past runs. No LLM here — pure OpenCV/PIL.

Features:
  - dpi_estimate:    Inferred DPI assuming an A4-ish page (max(w,h)/11).
  - contrast:        RMS contrast of the grayscale image (std/255).
  - skew_angle:      Hough-based dominant skew angle in degrees.
  - text_density:    Ratio of ink pixels (after Otsu) to total pixels.
  - est_font_size:   Mean connected-component height in pixels (font-size proxy).
  - noise_level:     Inverse Laplacian variance, normalized.
  - language_hint:   Always 'eng' for now (LightOnOCR is multilingual but our
                     downstream lexicon heuristic is English).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageProfile:
    width: int
    height: int
    dpi_estimate: float
    contrast: float
    skew_angle: float
    skew_angle_abs: float
    text_density: float
    est_font_size: float
    noise_level: float
    language_hint: str = "eng"

    def to_dict(self) -> dict:
        return asdict(self)


def _skew(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 360, 200)
    if lines is None:
        return 0.0
    angles = []
    for rho_theta in lines[:50]:
        theta = float(rho_theta[0][1])
        deg = (theta * 180.0 / np.pi) - 90.0
        if -30 <= deg <= 30:
            angles.append(deg)
    return float(np.median(angles)) if angles else 0.0


def _font_size(gray: np.ndarray) -> float:
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return 0.0
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    # Filter likely text components (3 <= h <= 80).
    heights = heights[(heights >= 3) & (heights <= 80)]
    return float(np.mean(heights)) if len(heights) else 0.0


def _noise(gray: np.ndarray) -> float:
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    # Higher Laplacian variance = sharper. Invert and normalize to ~[0,1].
    if lap_var <= 0:
        return 1.0
    return float(min(1.0, 200.0 / lap_var))


def perceive(image_path: str) -> ImageProfile:
    """Read the image and return a deterministic ImageProfile."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    contrast = float(np.std(gray) / 255.0)
    dpi_est = float(max(w, h) / 11.0)
    skew = _skew(gray)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    text_density = float(np.mean(bw > 0))
    font_size = _font_size(gray)
    noise = _noise(gray)

    return ImageProfile(
        width=int(w),
        height=int(h),
        dpi_estimate=round(dpi_est, 1),
        contrast=round(contrast, 3),
        skew_angle=round(skew, 2),
        skew_angle_abs=round(abs(skew), 2),
        text_density=round(text_density, 3),
        est_font_size=round(font_size, 1),
        noise_level=round(noise, 3),
    )
