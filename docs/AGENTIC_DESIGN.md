# Agentic Design — Mapping to Guideline Slides 19–32

This document maps each Phase-2 guideline requirement (slides 19–32 of the
"Professional Practices in IT — Phase 2" PDF) to the concrete implementation
file/function that satisfies it. Use this as a cross-reference when preparing
slides; it is also useful for the viva.

| Slide | Topic | Where it lives |
| ----- | ----- | -------------- |
| 19. **Technical limits of Phase 1** | Static logic, no autonomy, no intelligence | See `README.md` "What changed vs Phase 1" table; implicit in the diff between [phase1/src/](../../phase1/src/) and [phase2/src/](../src/) |
| 20. **Agentic system concept** | Perception → Decision → Action → Learning | The full loop in [src/agent/orchestrator.py](../src/agent/orchestrator.py) |
| 21. **Gap analysis** | Why Phase 1 isn't agentic | Phase 1 has no perception (no quality metrics), no decision (fixed thresholds), no learning (no memory). All three are added in `src/agent/` |
| 22. **Agentic vision** | Tool → Agent, Reactive → Proactive | The orchestrator runs unattended; the evaluator triggers retries proactively. |
| 23. **Agent architecture** | Input → Processing → Decision → Action → Feedback, with memory + tools | Orchestrator state machine + [memory.py](../src/agent/memory.py) + [src/tools/](../src/tools/) |
| 24. **Agent type selection** | Goal-based / Learning agent | We pick **Goal-based + Learning**. Goal = high-fidelity .docx (encoded in `Guardrails.quality_target = 0.75`). Learning = `LongTermMemory.recall` informs future plans. |
| 25. **Operational workflow** | Observe → Interpret → Decide → Act → Learn | `orchestrator.run_agent()`: `perceive` → `memory.recall` → `plan` → `run_preprocess`/`run_ocr`/`run_layout` → `evaluate` → `learn` |
| 26. **Intelligence layer** | ML / Rules / LLMs | Hybrid: LLM (Gemini, via the unified `google-genai` SDK) for [planner.py](../src/agent/planner.py), [evaluator.py](../src/agent/evaluator.py), and the post-run chat assistant in [streamlit_agentic.py](../src/ui/streamlit_agentic.py); rules for [perception.py](../src/agent/perception.py) and [quality_tool.py](../src/tools/quality_tool.py); ML for OCR ([ocr_tool.py](../src/tools/ocr_tool.py) — LightOnOCR-1B). |
| 27. **Memory & context** | Short vs long term | [memory.py](../src/agent/memory.py): `ShortTermMemory` dataclass (in-process per session) + `LongTermMemory` SQLite table + cosine-similarity `recall(profile, k=3)`. |
| 28. **Autonomy level** | Semi vs full | **Semi-autonomous.** The loop runs unattended, but a HITL approval gate exists (`HitlCallbacks.approve_plan`) and an HITL review banner appears below `Guardrails.require_hitl_approval_below = 0.60`. |
| 29. **Human-in-the-loop** | Where humans intervene | (1) Plan-approval gate, (2) sidebar override of memory persistence, (3) "Stop and re-run" via the Streamlit re-execution model, (4) 👍/👎 feedback that **updates** (does not duplicate) the run's long-term memory row, (5) post-run Gemini chat assistant where the user can interrogate any decision the agent made. |
| 30. **Ethical agent design** | Privacy, Bias, Transparency, User control | **Privacy:** [content_scanner.py](../src/safety/content_scanner.py) PII scan before persistence. **Bias:** the LLM only sees structured metrics + truncated excerpts — no demographic features. **Transparency:** every decision recorded in [audit_log.py](../src/safety/audit_log.py); rendered in the UI's reasoning trace. **User control:** consent banner ([consent.py](../src/ethics/consent.py)), persistence toggle, clear-memory button. |
| 31. **Risk assessment** | Incorrect decisions, over-automation, misuse | Mitigations: max 3 retries (`Guardrails.max_iterations`), HITL gate when score < 0.60, evaluator's deterministic floor (heuristic_aggregate gets 70% weight so a hallucinated LLM score can't bypass). |
| 32. **Safety mechanisms** | Logging, Override, Explainability | **Logging:** JSONL audit log per session. **Override:** `HitlCallbacks` + sidebar toggles. **Explainability:** every step is streamed live into an `st.status` container so the user sees decisions as they happen (not all at once at the end); planner + evaluator return rationale strings; the chat assistant lets the user ask follow-up questions grounded in the run's actual data. |

## Agent type — justification

We chose a **Goal-based + Learning** agent (slide 24) rather than a
reflex / utility agent because:

- **Goal-based**: the agent has an explicit, measurable goal —
  `quality_score >= 0.75`. The planner's output is conditioned on that goal,
  not on a fixed reflex mapping.
- **Learning**: the long-term memory accumulates `(profile, strategy, score,
  feedback)` tuples and feeds the top-k similar past runs into the planner's
  prompt. Over time the agent prefers strategies that have empirically
  worked on similar images.

A pure **utility-based agent** would require a continuous utility function
over output quality. Our quality score is an approximation but discrete-
threshold goals are sufficient and far simpler to verify, so goal-based
won the trade-off.

## Autonomy level — justification

We chose **semi-autonomous** rather than fully autonomous because:

- The agent's outputs are user-facing (.docx files). A 100% autonomous
  agent that silently produced low-fidelity documents would erode user
  trust (slide 7 — Importance of Ethical Decision Making).
- A HITL gate at low-quality thresholds is cheap (one click) and
  catastrophic-failure-mitigating (slide 31 — over-automation).
- The plan-approval checkbox lets cautious users supervise every run; the
  default is auto-approve so power users get fast iteration.
