"""
Streamlit UI for the agentic Document Converter.

Layout:
  Sidebar:  consent banner, memory controls, model status, past-runs viewer
  Main:     three-stage flow
              1. Upload + run
              2. Live reasoning trace (streamed inside an st.status container
                 — events appear as the agent emits them, not all at the end)
              3. Final docx download + 👍/👎 feedback (UPDATE, not duplicate)
              4. Post-run chat assistant — Gemini answers questions about
                 anything visible on screen (perception, plan, tool calls,
                 OCR text, evaluation).
"""
from __future__ import annotations

import json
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
        "chat_history": [],   # list of {"role": "user"|"assistant", "content": str}
        "chat_session": None, # the google-genai chat object (lazy)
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
                        f"• id={e['id']} score={e['score']:.2f} | "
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


# ---------- Per-step icon mapping for the live trace ---------- #
_STEP_ICONS = {
    "session.start":   ("🚀", "Session started"),
    "perception":      ("👁️", "Perception — extracted image profile"),
    "memory.recall":   ("🧠", "Memory — recalled similar past runs"),
    "planner":         ("🧭", "Planner — chose strategy"),
    "hitl.approve_plan": ("✅", "HITL — plan approved"),
    "tool.preprocess": ("🛠️", "Tool: preprocess"),
    "tool.ocr":        ("🔤", "Tool: OCR"),
    "tool.layout":     ("📐", "Tool: layout analysis"),
    "evaluator":       ("⚖️", "Evaluator — quality report"),
    "retry.scheduled": ("🔁", "Retry scheduled"),
    "tool.docx":       ("📄", "Built .docx"),
    "session.end":     ("🏁", "Session complete"),
}


def _approve_plan_callback(strategy) -> bool:
    if auto_approve:
        return True
    st.session_state["_pending_strategy"] = strategy.to_dict()
    return True  # Streamlit can't truly block — we still proceed.


# ---------- Run the agent with LIVE streaming trace ---------- #
if run_clicked and up is not None:
    st.session_state.trace = []
    st.session_state.feedback_submitted = False
    st.session_state.chat_history = []
    st.session_state.chat_session = None
    st.session_state.running = True

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tf:
        tf.write(up.getvalue())
        tmp_path = tf.name

    # Place the live status container on the RIGHT column so updates
    # appear next to the upload while the agent works.
    with col_right:
        st.subheader("2. Reasoning trace (live)")
        status = st.status("Agent loop running…", expanded=True)

        def _on_step(name: str, data: dict) -> None:
            # Persist for re-rendering on next script run.
            st.session_state.trace.append((name, data))
            # AND write into the live status container immediately so users
            # see each step as it happens (not all at once at the end).
            icon, label = _STEP_ICONS.get(name, ("•", name))
            with status:
                st.markdown(f"**{icon} {label}**")
                # Compact one-liner for common steps; full JSON for the big ones.
                if name == "perception":
                    st.write(
                        f"width={data.get('width')} height={data.get('height')} "
                        f"contrast={data.get('contrast')} skew={data.get('skew_angle')} "
                        f"noise={data.get('noise_level')} font≈{data.get('est_font_size')}px"
                    )
                elif name == "memory.recall":
                    st.write(f"recalled {data.get('count', 0)} similar past run(s).")
                elif name == "planner":
                    s = data.get("strategy", {})
                    st.write(
                        f"variant=`{s.get('preprocess_variant')}` "
                        f"tokens={s.get('ocr_max_tokens')} "
                        f"predicted_quality={s.get('predicted_quality')}"
                    )
                    if s.get("rationale"):
                        st.caption(f"💭 {s['rationale']}")
                    if data.get("used_fallback"):
                        st.caption("⚠️ LLM fallback used (no API key or error).")
                elif name == "tool.preprocess":
                    st.write(f"variant=`{data.get('variant')}` steps={data.get('steps')}")
                elif name == "tool.ocr":
                    st.write(f"device=`{data.get('device')}` chars={data.get('char_count')}")
                elif name == "tool.layout":
                    st.write(f"detected {data.get('line_count', 0)} text lines.")
                elif name == "evaluator":
                    st.write(
                        f"**score = {data.get('score')}** "
                        f"(iter {data.get('iteration', 0) + 1})"
                    )
                    if data.get("issues"):
                        st.caption("Issues: " + "; ".join(data["issues"]))
                    if data.get("retry_hint"):
                        st.caption(f"💡 hint: {data['retry_hint']}")
                elif name == "retry.scheduled":
                    st.write(f"Score {data.get('score')} below target — retrying with a different strategy.")
                elif name == "tool.docx":
                    st.write(f"document size: {data.get('bytes', 0)} bytes")
                elif name == "session.end":
                    st.write(
                        f"final score = {data.get('score')} | "
                        f"iterations = {data.get('iterations')} | "
                        f"elapsed = {data.get('elapsed_s')}s"
                    )
                else:
                    with st.expander("event data"):
                        st.json(data)

        cb = HitlCallbacks(approve_plan=_approve_plan_callback, on_step=_on_step)
        try:
            result = run_agent(
                image_path=tmp_path,
                title=title,
                persist_memory=st.session_state.persist_memory,
                callbacks=cb,
            )
            st.session_state.agent_result = result
            status.update(label="✅ Agent run complete", state="complete", expanded=False)
        except Exception as e:
            status.update(label=f"❌ Agent error: {e}", state="error")
            st.session_state.agent_result = None
        finally:
            st.session_state.running = False


# ---------- Replay full trace below (after a run, on subsequent re-renders) ---------- #
result: AgentResult | None = st.session_state.agent_result

if result is not None and not st.session_state.running:
    with col_right:
        # Only show the historical trace if the live container isn't currently rendering it.
        if not run_clicked:
            st.subheader("2. Reasoning trace")
            for name, data in st.session_state.trace:
                icon, label = _STEP_ICONS.get(name, ("•", name))
                with st.expander(f"{icon} {label}",
                                 expanded=(name in ("planner", "evaluator", "session.end"))):
                    st.json(data)


# ---------- Result section ---------- #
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

    # --- Feedback panel: UPDATE the existing memory row instead of inserting a duplicate. --- #
    if not st.session_state.feedback_submitted:
        st.subheader("Was the result good?")
        c1, c2, _ = st.columns([1, 1, 4])
        if c1.button("👍 Good"):
            _ = LongTermMemory().update_feedback(result.memory_row_id or -1, "good")
            st.session_state.feedback_submitted = True
            st.rerun()
        if c2.button("👎 Poor"):
            _ = LongTermMemory().update_feedback(result.memory_row_id or -1, "poor")
            st.session_state.feedback_submitted = True
            st.rerun()
    else:
        st.success("Feedback recorded. The agent will use this in future runs.")

    # ---------- 4. Post-run chat assistant ---------- #
    st.divider()
    st.subheader("4. Ask the assistant about this run")
    st.caption(
        "Ask anything about the perception metrics, the plan, the tool calls, "
        "the OCR text, or the evaluator's verdict. The assistant has full "
        "context of what's on screen."
    )

    # Build (or rebuild) the chat session lazily, anchoring it with all the
    # context that's currently on screen.
    def _build_chat_context(r: AgentResult) -> str:
        return (
            "You are a helpful assistant explaining the results of an autonomous "
            "Document Converter agent run to its user. Answer concisely and refer "
            "directly to the data below when relevant. If asked about something "
            "not in the data, say so plainly.\n\n"
            "=== IMAGE PROFILE (perception output) ===\n"
            f"{json.dumps(r.profile.to_dict(), indent=2)}\n\n"
            "=== CHOSEN STRATEGY (planner output) ===\n"
            f"{json.dumps(r.final_strategy.to_dict(), indent=2)}\n\n"
            "=== QUALITY REPORT (evaluator output) ===\n"
            f"score={r.final_report.score} | llm_score={r.final_report.llm_score}\n"
            f"heuristics={r.final_report.heuristics.__dict__}\n"
            f"issues={r.final_report.issues}\n"
            f"retry_hint={r.final_report.retry_hint}\n\n"
            "=== TOOL CALL TIMELINE (audit log) ===\n"
            + "\n".join(
                f"- {name}: {json.dumps(data, default=str)[:300]}"
                for name, data in st.session_state.trace
            )
            + "\n\n"
            "=== EXTRACTED OCR TEXT (truncated to 3000 chars) ===\n"
            f"{r.ocr_text[:3000]}\n"
        )

    if st.session_state.chat_session is None:
        st.session_state.chat_session = client.create_chat(_build_chat_context(result))

    # Render history.
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_msg = st.chat_input("Ask about the run…")
    if user_msg:
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                reply = client.chat_send(st.session_state.chat_session, user_msg)
            st.markdown(reply)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
