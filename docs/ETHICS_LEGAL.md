# Ethics, Legal & IPR Notes

Reference notes for slides 3–18 of the Phase-2 deliverable. Each section
points at concrete code or design choices in this repo.

## 1. Computing as a formal profession (slide 3)

Software development is a profession because it produces artifacts that
society relies on (medical, financial, educational systems). Our agentic
converter handles user-uploaded documents that may contain personal,
academic, or business information — that responsibility requires
professional standards in code quality, data handling, and transparency.

## 2. Ethics vs. Morals (slide 4)

- **Morals** = personal beliefs (e.g., "I would never read someone's
  document").
- **Ethics** = professional standards (ACM/IEEE codes; PECA 2016).

In this project we deliberately chose **professional responsibility** over
**personal convenience**: it would be more convenient to dump every
extracted text into a single SQLite column for "learning", but that
would violate users' reasonable privacy expectations. The
[content_scanner.py](../src/safety/content_scanner.py) + redaction-on-write
flow is the implementation of that choice.

## 3. Professional ethics (slide 5)

- **Code quality**: tools are pure-function-style, deterministic, and
  isolated by module boundaries. Phase-1 code is left untouched.
- **Security**: no raw OCR text is sent to any third-party API; only
  structured metrics and truncated excerpts go to Gemini.
- **User safety**: HITL gates, max-iteration cap, and explicit consent
  banner protect against over-automation harms.

## 4. Ethical decision making — the Speed-vs-Quality call (slide 6)

In Phase 1 we shipped a fixed pipeline because it was fast to ship.
For Phase 2 we considered:

- **Fast path**: bolt a chatbot wrapper onto the existing pipeline.
- **Right path**: redesign as a real decision-making agent.

We chose the right path. This is documented in the rubric note at the
top of the Phase-2 PDF ("Outstanding submissions: redesign decision-
making systems").

## 5. Ethical theories applied (slide 8) — Utilitarianism

We use **utilitarianism**: the action with the greatest expected utility
across all stakeholders is preferred.

- Users gain higher-fidelity output and clearer feedback loops.
- Society gains a less wasteful workflow (fewer manual retries → less
  compute → green-computing alignment).
- The developer gains a defensible, audit-ready system.

We also acknowledge **risks of addictive engagement** (slide 8,
TikTok-trap reference). Our UI has *no* engagement loops — no infinite
scroll, no notifications, no streaks. Each run is task-bounded.

## 6. Human-Centered Design

The reasoning trace UI exists because users have a right to understand
why a system made a decision. Every panel is collapsible to avoid
cognitive overload while preserving transparency.

## 7. ACM / IEEE Code of Ethics (slide 9)

**Principles followed:**

- **1.2 Avoid harm.** PII scanner + redaction policy.
- **1.3 Be honest and trustworthy.** Audit log + reasoning trace are
  honest reports of what the system did, not marketing.
- **1.6 Respect privacy.** Users opt into long-term memory; default
  posture stores no raw text even with consent.

**Principle potentially violated:**

- **1.6 Respect privacy** — partially. Two Gemini API call sites send
  text-bearing payloads to a third party:
  (a) the evaluator sends a *truncated* OCR excerpt (≤ 1500 chars), and
  (b) the post-run chat assistant seeds its context with up to 3000 chars
  of OCR text plus the audit trail.
  We mitigate by capping length, never sending PII-flagged content, and
  making the chat optional (it only runs if the user asks a question). A
  stricter privacy posture would require an on-device LLM. We document
  this trade-off in the consent notice and let users override (the chat
  panel simply does not appear when no API key is configured).

## 8. Ethical Decision Process — 4-step model (slide 10)

Worked example: **"Should the agent retry automatically when score is low?"**

1. **Identify the issue.** Low-quality outputs degrade trust; auto-retry
   wastes compute and risks infinite loops.
2. **Analyze stakeholders.** Users (want better quality), developers (want
   bounded cost), educators (don't want students gaming the system).
3. **Evaluate alternatives.** (a) Always retry — risks runaway cost.
   (b) Never retry — degrades quality. (c) Retry up to N times with a
   different strategy — bounded cost, improved quality.
4. **Justify decision.** We picked (c). N=3 is encoded in
   `Guardrails.max_iterations`. Each retry must use a *different*
   strategy than the prior one (the planner is given the prior failure).

**Cybersecurity / vulnerability disclosure dilemma:** if our PII scanner
fails to catch a new pattern (e.g., a non-standard ID format), we
should publish the gap and the patch transparently rather than silently
fix it. This is a future-work commitment.

## 9. Software development & industry practices (slide 11)

- **Communication:** README + AGENTIC_DESIGN.md + audit log give cold
  readers context.
- **Version control:** the project lives in git; phase boundaries are
  preserved by leaving Phase 1 untouched.
- **AI ethics & bias:** the LLM only sees image-quality metrics, not
  any demographic or content-themed features. We do not train a model
  on user uploads.

## 10. Trends in IT & agentic systems (slide 12)

The industry is shifting from "tools you click" to "agents that decide".
This project is a small instance of that shift: Phase 1 was a tool,
Phase 2 is an agent.

## 11. Career relevance (slide 13)

Skills demonstrated: AI + software engineering integration (LLM tool-use,
prompt design, structured-output handling), ethics-aware system design,
privacy-by-default data flows.

## 12. Virtual work & sustainability (slide 14)

- **Remote collaboration:** the project is designed to be runnable from
  any developer machine plus optional cloud deploy.
- **Green computing:** the agent's retry cap (N=3) bounds wasted
  compute; the heuristic-first evaluator avoids LLM calls for clear-cut
  cases (deterministic shortcut when heuristic_aggregate ≥ 0.85 — see
  evaluator.py for future optimization).

## 13. Legal aspects of computing (slide 15)

- **Data protection:** PECA 2016 (Pakistan) + GDPR principles.
  Implementation: PII scanner, redaction-on-write, opt-in long-term
  memory, clear-memory button.
- **User rights:** consent banner (consent.py); right-to-erasure
  honored via the "Clear long-term memory" button.

## 14. Intellectual Property Rights (slide 16)

- **Ownership of this app:** the source code is © its student authors;
  released under MIT.
- **Third-party IP:** LightOnOCR-1B-1025 is used under its model card
  license (cited in README). Streamlit, python-docx, OpenCV, PyTorch,
  and the unified `google-genai` SDK (the successor to the deprecated
  `google-generativeai` library) are used under their respective
  open-source licenses.
- **GDPR mindset:** lawful basis = explicit user consent at upload time;
  data minimization = profile + strategy + score, no raw text.

## 15. Computer crimes & risks (slide 17)

Risks specific to this app and their mitigations:

| Risk | Mitigation |
| ---- | ---------- |
| Data theft via memory exfiltration | Local SQLite; no remote sync; clear-memory button |
| Misuse to OCR documents the user doesn't own | Consent banner makes user attestation explicit |
| Unauthorized access to stored runs | Local-only by default; cloud deploy uses Streamlit's standard auth |
| LLM prompt injection via OCR text | Excerpts truncated; planner/evaluator schemas reject unknown fields |
| Prompt injection via chat assistant questions | Chat is read-only — it cannot trigger new tool calls or write to memory; system instruction explicitly scopes the assistant to *explaining* the run, not modifying it |
| Duplicate / inconsistent memory rows from feedback | Resolved by `LongTermMemory.update_feedback(row_id, …)` — feedback updates the existing row instead of inserting a new one |

## 16. Computer contracts (slide 18)

The Data & Processing Notice in `src/ethics/consent.py` is the user
agreement / terms-of-service for this app. Developer responsibilities
listed there: local processing of OCR, structured-only LLM calls,
opt-in memory, right-to-erasure, no server-side document retention.
