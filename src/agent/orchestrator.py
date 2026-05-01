"""
Orchestrator — runs the agent loop:

  Observe (perceive)
    → Recall (memory.recall)
    → Decide (planner.plan)
    → [HITL approval gate]
    → Act (preprocess + ocr + layout)
    → Evaluate (evaluator.evaluate)
    → Retry-or-finalize (guardrails.should_retry)
    → Build .docx
    → Learn (learner.learn) once user gives final feedback

The orchestrator is a pure Python state machine. It does NOT directly render
UI; it instead invokes user-supplied callbacks at HITL checkpoints. The
Streamlit UI (src/ui/streamlit_agentic.py) wires those callbacks to its
buttons and reasoning-trace panel.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from src.agent.evaluator import QualityReport, evaluate
from src.agent.learner import learn
from src.agent.memory import LongTermMemory, ShortTermMemory
from src.agent.perception import ImageProfile, perceive
from src.agent.planner import Strategy, plan
from src.llm.gemini_client import get_client
from src.safety.audit_log import AuditLog
from src.safety.guardrails import DEFAULTS, needs_hitl, should_retry
from src.tools.docx_tool import build_docx
from src.tools.layout_tool import LayoutAnalysis
from src.tools.layout_tool import run_layout
from src.tools.ocr_tool import run_ocr
from src.tools.preprocess_tool import run_preprocess


@dataclass
class HitlCallbacks:
    """Hooks the UI provides. Defaults auto-approve so the orchestrator runs headless."""
    approve_plan: Callable[[Strategy], bool] = lambda s: True
    on_step: Callable[[str, dict], None] = lambda name, data: None


@dataclass
class AgentResult:
    session_id: str
    profile: ImageProfile
    final_strategy: Strategy
    final_report: QualityReport
    docx_bytes: bytes
    ocr_text: str
    layout: LayoutAnalysis
    iterations: int
    memory_row_id: Optional[int] = None
    audit_events: List[dict] = field(default_factory=list)


def run_agent(
    image_path: str,
    title: str = "",
    persist_memory: bool = True,
    callbacks: Optional[HitlCallbacks] = None,
) -> AgentResult:
    cb = callbacks or HitlCallbacks()
    session_id = uuid.uuid4().hex[:12]
    audit = AuditLog(session_id)
    long_mem = LongTermMemory()
    short = ShortTermMemory(session_id=session_id)
    client = get_client()

    audit.log("session.start", {"session_id": session_id, "title": title,
                                 "llm_online": client.online, "model": client.model_name})
    cb.on_step("session.start", {"session_id": session_id, "llm_online": client.online})

    # OBSERVE
    t0 = time.time()
    profile = perceive(image_path)
    short.profile = profile.to_dict()
    audit.log("perception", profile.to_dict())
    cb.on_step("perception", profile.to_dict())

    # RECALL (long-term memory)
    recalls = long_mem.recall(profile.to_dict(), k=3)
    audit.log("memory.recall", {"count": len(recalls),
                                 "similarities": [round(r.similarity, 3) for r in recalls]})
    cb.on_step("memory.recall", {"count": len(recalls)})

    prior_attempt: Optional[dict] = None
    final_ocr = ""
    final_layout: Optional[LayoutAnalysis] = None
    final_strategy: Optional[Strategy] = None
    final_report: Optional[QualityReport] = None

    for iteration in range(DEFAULTS.max_iterations):
        # DECIDE
        strategy, plan_meta = plan(profile, recalls, prior_attempt, client)
        audit.log("planner", {"strategy": strategy.to_dict(), **plan_meta})
        cb.on_step("planner", {"iteration": iteration, "strategy": strategy.to_dict(),
                                "used_fallback": plan_meta.get("used_fallback")})

        # HITL APPROVAL (only on first iteration; retries auto-proceed)
        if iteration == 0:
            approved = cb.approve_plan(strategy)
            audit.log("hitl.approve_plan", {"approved": approved})
            if not approved:
                audit.log("session.aborted", {"reason": "user_rejected_plan"})
                raise RuntimeError("Plan rejected by user.")

        # ACT
        pre = run_preprocess(image_path, variant=strategy.preprocess_variant)
        audit.log("tool.preprocess",
                  {"variant": pre.variant, "applied_steps": pre.applied_steps})
        cb.on_step("tool.preprocess", {"variant": pre.variant, "steps": pre.applied_steps})

        ocr = run_ocr(pre.image, max_new_tokens=strategy.ocr_max_tokens)
        audit.log("tool.ocr", {"device": ocr.device, "max_tokens": ocr.max_new_tokens,
                                "char_count": len(ocr.text)})
        cb.on_step("tool.ocr", {"device": ocr.device, "char_count": len(ocr.text)})

        layout = run_layout(pre.image, thresholds=strategy.layout_thresholds)
        audit.log("tool.layout", {"line_count": len(layout.lines)})
        cb.on_step("tool.layout", {"line_count": len(layout.lines)})

        # EVALUATE
        report = evaluate(ocr.text, layout, strategy, client)
        audit.log("evaluator", {
            "score": report.score,
            "heuristics": report.heuristics.__dict__,
            "llm_score": report.llm_score,
            "issues": report.issues,
            "retry_hint": report.retry_hint,
            "used_fallback": report.used_fallback,
        })
        cb.on_step("evaluator", {
            "iteration": iteration, "score": report.score,
            "issues": report.issues, "retry_hint": report.retry_hint,
        })

        short.add_attempt(strategy.to_dict(), report.score, report.issues)
        final_ocr, final_layout, final_strategy, final_report = ocr.text, layout, strategy, report

        if not should_retry(report.score, iteration + 1):
            break

        prior_attempt = {
            "strategy": strategy.to_dict(),
            "score": report.score,
            "issues": report.issues + ([report.retry_hint] if report.retry_hint else []),
        }
        audit.log("retry.scheduled",
                  {"next_iteration": iteration + 1, "score": report.score})
        cb.on_step("retry.scheduled", {"next_iteration": iteration + 1, "score": report.score})

    assert final_layout and final_strategy and final_report

    # BUILD DOCX
    docx = build_docx(title=title, ocr_text=final_ocr, layout=final_layout)
    audit.log("tool.docx", {"bytes": len(docx)})
    cb.on_step("tool.docx", {"bytes": len(docx)})

    # LEARN — initial persistence with no user feedback yet. The returned row_id
    # is later UPDATED (not duplicated) when the user submits 👍/👎 in the UI.
    row_id = learn(
        session_id=session_id,
        profile=profile,
        strategy=final_strategy,
        score=final_report.score,
        user_feedback=None,
        ocr_text_for_pii_check=final_ocr,
        memory=long_mem,
        audit=audit,
        persist=persist_memory,
    )

    short.final_score = final_report.score
    audit.log("session.end",
              {"score": final_report.score, "iterations": len(short.attempts),
               "elapsed_s": round(time.time() - t0, 2),
               "needs_hitl_review": needs_hitl(final_report.score)})

    return AgentResult(
        session_id=session_id,
        profile=profile,
        final_strategy=final_strategy,
        final_report=final_report,
        docx_bytes=docx,
        ocr_text=final_ocr,
        layout=final_layout,
        iterations=len(short.attempts),
        memory_row_id=row_id,
        audit_events=audit.events,
    )
