"""
Evaluator — scores the candidate output and decides whether to retry.

Hybrid design:
  1. Deterministic heuristics from quality_tool.py give us a fast 0–1 aggregate.
  2. The LLM critiques the markdown excerpt and returns issues + a retry hint.
     IMPORTANT: only a *truncated, sanitized* excerpt is sent to the LLM, never
     the full document. PII detection in safety/content_scanner is done elsewhere
     (before memory writes); here we just cap text length to bound exposure.

Final QualityReport.score = 0.7 * heuristic_aggregate + 0.3 * llm_score.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.agent.planner import Strategy
from src.llm.gemini_client import GeminiClient
from src.tools.layout_tool import LayoutAnalysis
from src.tools.quality_tool import HeuristicScores, score_output


@dataclass
class QualityReport:
    score: float
    heuristics: HeuristicScores
    llm_score: float
    issues: List[str]
    retry_hint: str
    used_fallback: bool


CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "llm_score": {"type": "number"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "retry_hint": {"type": "string"},
    },
    "required": ["llm_score", "issues", "retry_hint"],
}


CRITIC_SYSTEM = """\
You are the evaluation module of an autonomous Document Converter agent.
You receive a TRUNCATED excerpt of OCR-extracted markdown text plus deterministic
quality signals. Your job: rate the output's likely fidelity 0–1, list up to 4
concrete issues you observe (e.g. 'garbled token rn|@', 'broken table row',
'inconsistent heading levels'), and write ONE short retry_hint (<= 25 words)
suggesting what the planner should change next time (e.g. 'use aggressive
preprocess to fix garbled chars in low-contrast region').

If the output looks fine, llm_score >= 0.85, issues = [], retry_hint = "".
"""


def _excerpt(text: str, limit: int = 1500) -> str:
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.7)]
    tail = text[-int(limit * 0.3):]
    return head + "\n...\n[truncated]\n...\n" + tail


def evaluate(
    ocr_text: str,
    layout: LayoutAnalysis,
    strategy: Strategy,
    client: GeminiClient,
) -> QualityReport:
    h = score_output(ocr_text, layout_line_count=len(layout.lines))

    # LLM critique
    excerpt = _excerpt(ocr_text)
    user = (
        f"DETERMINISTIC SIGNALS:\n"
        f"  lexicon_hit_rate={h.lexicon_hit_rate}\n"
        f"  line_count_delta={h.line_count_delta}\n"
        f"  markdown_validity={h.markdown_validity}\n"
        f"  non_ascii_ratio={h.non_ascii_ratio}\n"
        f"  heuristic_aggregate={h.aggregate}\n\n"
        f"STRATEGY USED:\n"
        f"  variant={strategy.preprocess_variant} tokens={strategy.ocr_max_tokens}\n\n"
        f"OUTPUT EXCERPT (truncated):\n{excerpt}\n"
    )
    fb = {
        "llm_score": float(h.aggregate),
        "issues": ["LLM offline — using heuristic aggregate as score."] if h.aggregate < 0.7 else [],
        "retry_hint": "Try a stronger preprocess variant." if h.aggregate < 0.5 else "",
    }
    resp = client.generate_json(
        system=CRITIC_SYSTEM,
        user=user,
        schema=CRITIC_SCHEMA,
        fallback=fb,
    )
    j = resp.json_obj
    llm_score = float(max(0.0, min(1.0, j.get("llm_score", h.aggregate))))
    issues = [str(s) for s in j.get("issues", []) if isinstance(s, (str, int, float))][:4]
    hint = str(j.get("retry_hint", ""))

    final = round(0.7 * h.aggregate + 0.3 * llm_score, 3)
    return QualityReport(
        score=final,
        heuristics=h,
        llm_score=llm_score,
        issues=issues,
        retry_hint=hint,
        used_fallback=resp.used_fallback,
    )
