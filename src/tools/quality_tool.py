"""
Quality heuristics — deterministic signals the evaluator combines with LLM critique.

Heuristics are deliberately cheap and explainable:
  - lexicon_hit_rate:    fraction of extracted tokens that look like real words
                         (alpha tokens >= 2 chars). Catches OCR garbage like "rn|@#".
  - line_count_delta:    |layout_lines - non_empty_text_lines| / max(...). Big delta
                         suggests OCR/layout disagreement.
  - markdown_validity:   1.0 if balanced ** _ ` markers and no orphan list/heading
                         markers; otherwise penalized.
  - non_ascii_ratio:     ratio of non-ASCII chars (very high = encoding problem).

The agent's evaluator combines these into a 0-1 score; the LLM provides a
qualitative critique on top.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class HeuristicScores:
    lexicon_hit_rate: float
    line_count_delta: float
    markdown_validity: float
    non_ascii_ratio: float
    aggregate: float


_TOKEN_RE = re.compile(r"[A-Za-z]{2,}")


def _lexicon_hit_rate(text: str) -> float:
    tokens = re.findall(r"\S+", text)
    if not tokens:
        return 0.0
    wordy = sum(1 for t in tokens if _TOKEN_RE.search(t))
    return wordy / len(tokens)


def _line_count_delta(text: str, layout_line_count: int) -> float:
    non_empty = [ln for ln in text.splitlines() if ln.strip()]
    if not non_empty and layout_line_count == 0:
        return 0.0
    denom = max(len(non_empty), layout_line_count, 1)
    return abs(len(non_empty) - layout_line_count) / denom


def _markdown_validity(text: str) -> float:
    score = 1.0
    # Balanced markers.
    for marker in ("**", "__", "*", "_", "`"):
        # Only count standalone markers; quick heuristic by total occurrence parity.
        occ = text.count(marker)
        if marker in ("*", "_"):
            # subtract paired ** / __ counts already covered.
            if marker == "*":
                occ -= 2 * text.count("**")
            else:
                occ -= 2 * text.count("__")
        if occ < 0:
            occ = 0
        if occ % 2 != 0:
            score -= 0.1
    # Orphan fenced code.
    if text.count("```") % 2 != 0:
        score -= 0.2
    return max(0.0, min(1.0, score))


def _non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    n = sum(1 for c in text if ord(c) > 127)
    return n / len(text)


def score_output(text: str, layout_line_count: int) -> HeuristicScores:
    """Compute deterministic quality signals for an OCR+layout output."""
    lhr = _lexicon_hit_rate(text)
    lcd = _line_count_delta(text, layout_line_count)
    mv = _markdown_validity(text)
    nar = _non_ascii_ratio(text)

    # Aggregate: reward lexicon + markdown, penalize delta + non-ascii.
    aggregate = (
        0.45 * lhr
        + 0.25 * mv
        + 0.20 * (1.0 - min(1.0, lcd))
        + 0.10 * (1.0 - min(1.0, nar * 4))  # 25% non-ascii -> 0
    )
    return HeuristicScores(
        lexicon_hit_rate=round(lhr, 3),
        line_count_delta=round(lcd, 3),
        markdown_validity=round(mv, 3),
        non_ascii_ratio=round(nar, 3),
        aggregate=round(max(0.0, min(1.0, aggregate)), 3),
    )
