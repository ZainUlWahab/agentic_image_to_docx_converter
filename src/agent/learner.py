"""
Learner — writes the outcome of an agent run to long-term memory so future
sessions can recall similar runs.

Privacy posture (PECA 2016 / GDPR mindset):
  - We NEVER store raw OCR text.
  - We always scan for PII first; if any is detected we still store the run
    (so the agent can learn 'aggressive worked best for this profile') but
    flag it as pii_redacted=True and store no user-visible feedback string.
  - The user can opt out of long-term persistence in the UI sidebar.
"""
from __future__ import annotations

from typing import Optional

from src.agent.memory import LongTermMemory
from src.agent.perception import ImageProfile
from src.agent.planner import Strategy
from src.safety.audit_log import AuditLog
from src.safety.content_scanner import scan


def learn(
    *,
    session_id: str,
    profile: ImageProfile,
    strategy: Strategy,
    score: float,
    user_feedback: Optional[str],
    ocr_text_for_pii_check: str,
    memory: LongTermMemory,
    audit: AuditLog,
    persist: bool = True,
) -> Optional[int]:
    """
    Persist a run to long-term memory. Returns the row id (None if skipped).
    """
    if not persist:
        audit.log("learn.skipped", {"reason": "user_opted_out"})
        return None

    pii = scan(ocr_text_for_pii_check)
    feedback = user_feedback if not pii.has_pii else None
    audit.log(
        "learn.pii_scan",
        {"has_pii": pii.has_pii, "matched_kinds": pii.matched_kinds},
    )
    row_id = memory.write(
        session_id=session_id,
        profile=profile.to_dict(),
        strategy=strategy.to_dict(),
        score=score,
        feedback=feedback,
        pii_redacted=pii.has_pii,
    )
    audit.log("learn.persisted", {"row_id": row_id, "score": score, "redacted": pii.has_pii})
    return row_id
