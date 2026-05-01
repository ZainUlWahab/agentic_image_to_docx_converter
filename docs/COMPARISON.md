# Phase 1 vs Phase 2 — Comparative Analysis

This is the canonical version of the comparison table required by Section
III of the Phase-2 guidelines. Use it directly in slide 22 / the
comparative-analysis slide.

| Feature              | Phase 1 (Tool)                                  | Phase 2 (Agent)                                                                       |
| -------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------- |
| **Control**          | User-driven 5-step wizard                       | System-driven `orchestrator.run_agent()` loop                                         |
| **Intelligence**     | Static — fixed thresholds, single OCR call      | Adaptive — LLM planner picks per-image strategy; learning over time                   |
| **Behavior**         | Reactive — runs once, returns                   | Proactive — self-evaluates, retries with different strategy on low score              |
| **Perception**       | None                                            | `perception.py` extracts DPI / contrast / skew / font-size / noise                    |
| **Decision-making**  | Hard-coded                                      | `planner.py` Gemini-driven; rationale logged                                          |
| **Memory**           | None                                            | Short-term scratchpad (`ShortTermMemory`) + long-term SQLite (`LongTermMemory`)        |
| **Learning**         | Never                                           | `learner.py` writes (profile, strategy, score, feedback); planner recalls top-k       |
| **Self-evaluation**  | None                                            | `evaluator.py` — heuristic + LLM critique → 0–1 score, retry hint                     |
| **Retries**          | Not supported                                   | Up to 3 retries, each with a different strategy (`Guardrails.max_iterations`)         |
| **Tool selection**   | Fixed pipeline                                  | Agent picks `preprocess_variant` ∈ {light, standard, aggressive}                      |
| **Param tuning**     | None                                            | Agent picks `ocr_max_tokens`, `bold_density`, `italic_angle_min/max`                  |
| **Ethics**           | Implicit                                        | Consent banner, PII scanner, opt-in memory, redaction-on-write                        |
| **Safety**           | Implicit                                        | Audit log (JSONL), guardrails (max iter, HITL gate), explicit override hooks          |
| **Transparency**     | None                                            | Live *streaming* reasoning trace (events appear via `st.status` as they happen, not all at end); per-step `data` payloads; planner + evaluator rationales |
| **HITL**             | The whole tool *is* HITL                        | Plan-approval gate, sidebar overrides, 👍/👎 feedback (updates existing memory row, no duplicates), clear-memory button |
| **Post-run Q&A**     | None                                            | Gemini-powered chat assistant seeded with the full run context — answers user questions about perception, plan, tool calls, OCR text, evaluation |
| **Privacy posture**  | All processing local                            | Local OCR + local SQLite; only structured metrics + truncated excerpts to Gemini      |
| **External LLM**     | None                                            | Google Gemini via the new unified `google-genai` SDK (default `gemini-2.5-flash`); falls back to heuristic when no API key |
| **Failure mode**     | Bad input → bad output, silently                | Bad input → low score → retry with stronger preprocess → escalates HITL banner if low |
| **Code organization**| Flat `src/` (5 modules)                         | Layered: `agent/`, `tools/`, `llm/`, `safety/`, `ethics/`, `ui/`                       |

## Concrete behavioral example

**Input:** a phone photo of a textbook page, taken in low light, with ~3°
skew.

| Step | Phase 1                                    | Phase 2                                                                                       |
| ---- | ------------------------------------------ | --------------------------------------------------------------------------------------------- |
| 1    | Apply fixed preprocess (CLAHE, denoise…)   | `perception` reports contrast=0.14, skew=3.1, noise=0.62                                       |
| 2    | OCR with 1024 tokens                       | Planner sees low contrast + high noise → picks `aggressive` variant, 1024 tokens               |
| 3    | Layout w/ fixed thresholds                 | Layout with `bold_density=0.16` (lowered for low-contrast)                                    |
| 4    | Build .docx                                | Evaluator reports score=0.51 with issue "garbled tokens in lower half"                        |
| 5    | Done                                       | Retry: planner picks `aggressive` again but bumps `ocr_max_tokens` to 1536                    |
| 6    | —                                          | Evaluator now reports score=0.78 → finalize → build .docx                                     |
| 7    | —                                          | Learner writes `(profile, strategy, 0.78)` so next time a similar image picks the same strat. |
| 8    | —                                          | User asks the chat assistant "why did you switch to aggressive?" — Gemini answers using the audit trail and perception metrics from this exact run. |
| 9    | —                                          | User clicks 👍; the same row is **updated** with `feedback='good'` (no duplicate insert). |
