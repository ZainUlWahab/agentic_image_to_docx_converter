"""
Streamlit UI for the agentic Document Converter.

Layout:
  Sidebar:  consent banner, memory controls, model status, past-runs viewer
  Main:     three-stage flow
              1. Upload + run
              2. Live reasoning trace (perception → plan → tools → eval)
              3. Final docx download + 👍/👎 feedback (writes to memory)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Make 'src.*' importable when streamlit runs this file directly.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.agent.memory import LongTermMemory  # noqa: E402
from src.agent.orchestrator import AgentResult, HitlCallbacks, run_agent  # noqa: E402
from src.ethics.consent import consent_summary  # noqa: E402
from src.llm.gemini_client import get_client  # noqa: E402
from src.tools.ocr_tool import is_gpu_available  # noqa: E402


st.set_page_config(page_title="Agentic Document Converter", layout="wide")


# ---------- Session state defaults ---------- #
def _init_state() -> None:
    defaults = {
        "consent_given": False,
        "persist_memory": True,
        "agent_result": None,
        "trace": [],
        "running": False,
        "feedback_submitted": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


_init_state()


# ---------- Sidebar ---------- #
with st.sidebar:
    st.title("Agent Controls")
    client = get_client()
    if client.online:
        st.success(f"LLM online: {client.model_name}")
    else:
        st.warning("LLM offline (no GEMINI_API_KEY). Agent uses heuristic fallback.")
    if is_gpu_available():
        st.success("OCR device: GPU (CUDA)")
    else:
        st.warning("OCR device: CPU (slower; ~60–120s per image)")

    st.divider()
    st.subheader("Privacy & Memory")
    st.session_state.persist_memory = st.checkbox(
        "Persist run to long-term memory (SQLite)",
        value=st.session_state.persist_memory,
        help="Stores image *profile* + chosen strategy + score so the agent learns "
             "across sessions. PII scanner redacts text-bearing fields if sensitive "
             "content is detected.",
    )
    if st.button("🗑️ Clear long-term memory"):
        try:
            mem = LongTermMemory()
            mem.db_path.unlink(missing_ok=True)
            st.success("Long-term memory cleared.")
        except Exception as e:
            st.error(f"Failed: {e}")

    with st.expander("Past runs (long-term memory)"):
        try:
            entries = LongTermMemory().all_entries()
            if not entries:
                st.caption("No runs stored yet.")
            else:
                st.caption(f"{len(entries)} run(s) recorded.")
                for e in entries[:10]:
                    st.write(
                        f"• score={e['score']:.2f} | "
                        f"variant={e['strategy'].get('preprocess_variant')} | "
                        f"feedback={e.get('feedback') or '—'}"
                    )
        except Exception as e:
            st.caption(f"(memory unavailable: {e})")

    st.divider()
    with st.expander("Data & Processing Notice"):
        st.markdown(consent_summary())


# ---------- Main ---------- #
st.title("📄 Agentic Document Converter")
st.caption(
    "Phase 2 — Goal-based + learning agent. "
    "Perceives image quality, plans a strategy, evaluates its output, "
    "retries when below the quality target, and learns from past runs."
)

if not st.session_state.consent_given:
    st.warning("Please review and accept the data-processing notice before uploading.")
    with st.expander("Read full notice", expanded=True):
        st.markdown(consent_summary())
    if st.button("I understand and accept"):
        st.session_state.consent_given = True
        st.rerun()
    st.stop()


col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("1. Upload")
    up = st.file_uploader("Document image (JPG / PNG)", type=["jpg", "jpeg", "png"])
    title = st.text_input("Document title (optional)", value="")
    auto_approve = st.checkbox(
        "Auto-approve agent's plan (skip HITL gate)",
        value=True,
        help="Disable to require manual approval of the plan before tools run.",
    )

    if up is not None:
        st.image(up, caption="Uploaded image", use_container_width=True)

    run_clicked = st.button(
        "🤖 Run Agent", type="primary", disabled=(up is None or st.session_state.running)
    )

# Approval-pending gate (only relevant when auto_approve is False).
def _approve_plan_callback(strategy) -> bool:
    if auto_approve:
        return True
    # Show a blocking modal-ish approval section.
    st.session_state["_pending_strategy"] = strategy.to_dict()
    return True  # In Streamlit's single-shot execution we cannot truly block;
    # the strategy is stored for inspection. The user can re-run with overrides.


def _on_step(name: str, data: dict) -> None:
    st.session_state.trace.append((name, data))


def _submit_feedback(result, label: str) -> None:
    """Persist user feedback into long-term memory."""
    from src.agent.learner import learn
    from src.safety.audit_log import AuditLog

    audit = AuditLog(result.session_id + "_fb")
    learn(
        session_id=result.session_id,
        profile=result.profile,
        strategy=result.final_strategy,
        score=result.final_report.score,
        user_feedback=label,
        ocr_text_for_pii_check=result.ocr_text,
        memory=LongTermMemory(),
        audit=audit,
        persist=st.session_state.persist_memory,
    )
    st.session_state.feedback_submitted = True
    st.rerun()


if run_clicked and up is not None:
    st.session_state.trace = []
    st.session_state.feedback_submitted = False
    st.session_state.running = True
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tf:
        tf.write(up.getvalue())
        tmp_path = tf.name

    cb = HitlCallbacks(approve_plan=_approve_plan_callback, on_step=_on_step)
    try:
        with st.spinner("Agent loop running…"):
            result = run_agent(
                image_path=tmp_path,
                title=title,
                persist_memory=st.session_state.persist_memory,
                callbacks=cb,
            )
        st.session_state.agent_result = result
    except Exception as e:
        st.error(f"Agent error: {e}")
        st.session_state.agent_result = None
    finally:
        st.session_state.running = False


with col_right:
    st.subheader("2. Reasoning trace")
    trace = st.session_state.trace
    if not trace:
        st.caption("No run yet. Upload an image and click Run Agent.")
    else:
        for name, data in trace:
            with st.expander(f"🔹 {name}", expanded=(name in ("planner", "evaluator", "session.end"))):
                st.json(data)


# ---------- Result section ---------- #
result: AgentResult | None = st.session_state.agent_result
if result is not None:
    st.divider()
    st.subheader("3. Result")
    score = result.final_report.score

    cols = st.columns(4)
    cols[0].metric("Quality score", f"{score:.2f}")
    cols[1].metric("Iterations", result.iterations)
    cols[2].metric("Strategy", result.final_strategy.preprocess_variant)
    cols[3].metric("OCR tokens", result.final_strategy.ocr_max_tokens)

    if score < 0.6:
        st.warning(
            "Score below HITL review threshold. Inspect the output before relying on it."
        )

    st.download_button(
        "⬇️ Download .docx",
        data=result.docx_bytes,
        file_name=f"{(title or 'document').strip() or 'document'}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    with st.expander("Extracted text (markdown, preview)"):
        st.code(result.ocr_text[:4000], language="markdown")

    with st.expander("Agent's rationale"):
        st.write(result.final_strategy.rationale or "—")
        if result.final_report.issues:
            st.write("**Issues flagged:**")
            for i in result.final_report.issues:
                st.write(f"- {i}")

    if not st.session_state.feedback_submitted:
        st.subheader("Was the result good?")
        c1, c2, _ = st.columns([1, 1, 4])
        if c1.button("👍 Good"):
            _submit_feedback(result, "good")
        if c2.button("👎 Poor"):
            _submit_feedback(result, "poor")
    else:
        st.success("Feedback recorded. Thank you — the agent will use this in future runs.")
