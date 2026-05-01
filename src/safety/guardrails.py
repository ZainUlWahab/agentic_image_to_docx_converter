"""
Guardrails — hard limits enforced by the orchestrator regardless of what
the LLM planner suggests. Implements the 'Safety Mechanisms' guideline
(slide 32: Logging, Override, Explainability) plus the 'Risk Assessment'
guideline (slide 31: incorrect decisions, over-automation, misuse).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Guardrails:
    max_iterations: int = 3
    quality_target: float = 0.75
    min_acceptable: float = 0.45
    max_ocr_tokens: int = 2048
    require_hitl_approval_below: float = 0.60
    timeout_seconds: int = 300


DEFAULTS = Guardrails()


def clamp_ocr_tokens(requested: int, gr: Guardrails = DEFAULTS) -> int:
    return max(64, min(int(requested), gr.max_ocr_tokens))


def should_retry(score: float, iteration: int, gr: Guardrails = DEFAULTS) -> bool:
    return score < gr.quality_target and iteration < gr.max_iterations


def needs_hitl(score: float, gr: Guardrails = DEFAULTS) -> bool:
    return score < gr.require_hitl_approval_below
