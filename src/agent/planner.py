"""
Planner — the LLM-driven decision maker.

Given:
  - The ImageProfile (perception output)
  - Top-k similar past runs from long-term memory
  - The previous attempt's quality report (if this is a retry)
the planner produces a typed Strategy specifying which preprocess variant to
use, OCR token budget, and layout thresholds.

The LLM is asked to return strict JSON matching `STRATEGY_SCHEMA`. If the
Gemini client is offline (no API key), we fall back to a rule-based heuristic
so the demo still works without keys.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, List, Optional

from src.agent.memory import RecallEntry
from src.agent.perception import ImageProfile
from src.llm.gemini_client import GeminiClient
from src.safety.guardrails import DEFAULTS, clamp_ocr_tokens
from src.tools.layout_tool import LayoutThresholds
from src.tools.preprocess_tool import PreprocessVariant


@dataclass
class Strategy:
    preprocess_variant: PreprocessVariant
    ocr_max_tokens: int
    layout_thresholds: LayoutThresholds
    predicted_quality: float
    rationale: str

    def to_dict(self) -> dict:
        return {
            "preprocess_variant": self.preprocess_variant,
            "ocr_max_tokens": self.ocr_max_tokens,
            "layout_thresholds": asdict(self.layout_thresholds),
            "predicted_quality": self.predicted_quality,
            "rationale": self.rationale,
        }


STRATEGY_SCHEMA = {
    "type": "object",
    "properties": {
        "preprocess_variant": {
            "type": "string",
            "enum": ["light", "standard", "aggressive"],
        },
        "ocr_max_tokens": {"type": "integer"},
        "bold_density": {"type": "number"},
        "italic_angle_min": {"type": "number"},
        "italic_angle_max": {"type": "number"},
        "predicted_quality": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["preprocess_variant", "ocr_max_tokens", "predicted_quality", "rationale"],
}


SYSTEM_PROMPT = """\
You are the planning module of an autonomous Document Converter agent.
Your job: choose the best image-processing strategy for an OCR + layout
pipeline that converts a page image into a Word document.

Available preprocess variants:
  - "light":      minimal — only mild upscale. Good for clean digital screenshots.
  - "standard":   CLAHE + denoise + adaptive threshold + deskew + 2x upscale.
                  Default for typical scans.
  - "aggressive": stronger denoise + threshold + 2.5x upscale. Use for noisy
                  or low-contrast phone photos / old scans.

Layout thresholds (advisory; pick reasonable values):
  - bold_density:        ink-density threshold to call a line bold (default 0.18,
                         range ~0.10–0.30). High contrast scans -> raise it.
  - italic_angle_min/max: degree band for italic detection (default 10–25).

Constraints:
  - ocr_max_tokens between 256 and 2048.
  - predicted_quality between 0 and 1.
  - rationale: ONE short sentence (<= 30 words) explaining your reasoning.

Return strictly the JSON schema. Do not invent fields.
"""


def _heuristic_fallback(profile: ImageProfile, prior: Optional[dict]) -> Strategy:
    """Used when the LLM is offline or returns garbage."""
    variant: PreprocessVariant = "standard"
    if profile.contrast > 0.28 and profile.noise_level < 0.30 and profile.skew_angle_abs < 1.0:
        variant = "light"
    if profile.contrast < 0.15 or profile.noise_level > 0.55 or profile.skew_angle_abs > 2.5:
        variant = "aggressive"

    # Escalate on retry.
    if prior:
        prior_variant = prior.get("strategy", {}).get("preprocess_variant")
        if prior_variant == "light":
            variant = "standard"
        elif prior_variant == "standard":
            variant = "aggressive"

    tokens = 1024 if profile.text_density > 0.05 else 512
    bd = 0.22 if profile.contrast > 0.25 else 0.16
    return Strategy(
        preprocess_variant=variant,
        ocr_max_tokens=clamp_ocr_tokens(tokens),
        layout_thresholds=LayoutThresholds(bold_density=bd),
        predicted_quality=0.7,
        rationale=f"Heuristic fallback chose '{variant}' from contrast={profile.contrast}, "
                  f"noise={profile.noise_level}, skew={profile.skew_angle_abs}.",
    )


def _user_prompt(profile: ImageProfile, recalls: List[RecallEntry], prior: Optional[dict]) -> str:
    lines = ["IMAGE PROFILE:", str(profile.to_dict())]
    if recalls:
        lines.append("\nTOP SIMILAR PAST RUNS (from long-term memory):")
        for r in recalls:
            lines.append(
                f"  - similarity={r.similarity:.2f} score={r.score:.2f} "
                f"strategy={r.strategy} feedback={r.feedback or '-'}"
            )
    else:
        lines.append("\nNo similar past runs in memory yet.")

    if prior:
        lines.append("\nPRIOR ATTEMPT THIS SESSION (failed quality target):")
        lines.append(f"  strategy: {prior.get('strategy')}")
        lines.append(f"  score:    {prior.get('score')}")
        lines.append(f"  issues:   {prior.get('issues')}")
        lines.append("Plan a *different* strategy that addresses these issues.")
    else:
        lines.append("\nThis is the first attempt. Plan an initial strategy.")

    return "\n".join(lines)


def plan(
    profile: ImageProfile,
    recalls: List[RecallEntry],
    prior_attempt: Optional[dict],
    client: GeminiClient,
) -> tuple[Strategy, dict]:
    """Return (Strategy, llm_meta) where llm_meta carries fallback/error flags."""
    fallback_strategy = _heuristic_fallback(profile, prior_attempt)
    fallback_json = {
        "preprocess_variant": fallback_strategy.preprocess_variant,
        "ocr_max_tokens": fallback_strategy.ocr_max_tokens,
        "bold_density": fallback_strategy.layout_thresholds.bold_density,
        "italic_angle_min": fallback_strategy.layout_thresholds.italic_angle_min,
        "italic_angle_max": fallback_strategy.layout_thresholds.italic_angle_max,
        "predicted_quality": fallback_strategy.predicted_quality,
        "rationale": fallback_strategy.rationale,
    }

    resp = client.generate_json(
        system=SYSTEM_PROMPT,
        user=_user_prompt(profile, recalls, prior_attempt),
        schema=STRATEGY_SCHEMA,
        fallback=fallback_json,
    )
    j = resp.json_obj

    variant = j.get("preprocess_variant", "standard")
    if variant not in ("light", "standard", "aggressive"):
        variant = "standard"

    strat = Strategy(
        preprocess_variant=variant,  # type: ignore[arg-type]
        ocr_max_tokens=clamp_ocr_tokens(int(j.get("ocr_max_tokens", 1024))),
        layout_thresholds=LayoutThresholds(
            bold_density=float(j.get("bold_density", 0.18)),
            italic_angle_min=float(j.get("italic_angle_min", 10.0)),
            italic_angle_max=float(j.get("italic_angle_max", 25.0)),
        ),
        predicted_quality=float(j.get("predicted_quality", 0.7)),
        rationale=str(j.get("rationale", "")),
    )
    meta = {
        "used_fallback": resp.used_fallback,
        "raw_excerpt": resp.raw_text[:300],
    }
    return strat, meta
