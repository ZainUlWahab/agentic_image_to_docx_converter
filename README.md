# Phase 2 — Agentic Document Converter

Transformation of the Phase 1 Document Converter into a **purely agentic system**
with autonomous perception, decision-making, action, learning, and explicit
ethical / safety scaffolding.

> Course: Professional Practices in IT — Final Project, Phase 2
> Students: Sahal Saeed (22i-0476), Zain Ul Wahab (22i-0491)

## What changed vs Phase 1

| Aspect          | Phase 1                | Phase 2                                       |
| --------------- | ---------------------- | --------------------------------------------- |
| Control         | User-driven wizard     | System-driven agent loop                      |
| Intelligence    | Static rules           | Adaptive (LLM planner + heuristic evaluator)  |
| Behavior        | Reactive               | Proactive (self-evaluates and retries)        |
| Memory          | None                   | Short-term scratchpad + long-term SQLite kNN  |
| Decision making | Hard-coded thresholds  | Strategy chosen per-image from profile + recall |
| Safety          | Implicit               | Audit log, PII scanner, guardrails, HITL gate |
| Transparency    | Output only            | Live streaming reasoning trace + post-run chat assistant |
| LLM             | None                   | Google Gemini via the new unified `google-genai` SDK |

## Architecture

```
[Image]
   │
   ▼
Perception ─► Memory.recall ─► Planner (LLM) ─► [HITL approval]
                                       │
                                       ▼
                         Preprocess ─► OCR ─► Layout
                                       │
                                       ▼
                                  Evaluator (LLM + heuristics)
                                       │
                            score < target & retries left ─► back to Planner
                                       │
                                       ▼
                                  Build .docx
                                       │
                                       ▼
                          Learner ─► SQLite long-term memory
                                       │
                                       ▼
                              Chat assistant (Gemini)
                              answers user questions about
                              the run with full context
```

See [docs/AGENTIC_DESIGN.md](docs/AGENTIC_DESIGN.md) for the full mapping
between guideline slides 19–32 and the implementation files.

## Setup

```bash
# 1. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install git+https://github.com/huggingface/transformers
pip install -r requirements.txt

# 2. Configure the LLM brain (optional — agent falls back to heuristics if absent,
#    but the post-run chat assistant requires a key to function)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
# GEMINI_MODEL defaults to gemini-2.5-flash; override in .env if you want a
# different model (e.g. gemini-3-flash-preview).

# 3. Run
python main.py
```

The app opens at <http://localhost:8501>.

## Streamlit Cloud deploy

1. Push this folder to a GitHub repo.
2. Create the app on share.streamlit.io pointing at `phase2/main.py`.
3. In **Secrets**, paste the contents of `.streamlit/secrets.toml.example`
   filled in with your real `GEMINI_API_KEY`.
4. Note: cloud filesystem is ephemeral, so long-term memory resets on
   container restart. OCR runs CPU-only (~60–120s per image).

## Project Structure

```
phase2/
├── src/
│   ├── agent/            # Perception, planner, evaluator, learner, orchestrator, memory
│   ├── tools/            # preprocess / ocr / layout / docx / quality
│   ├── llm/              # Gemini client
│   ├── safety/           # audit_log, content_scanner, guardrails
│   ├── ethics/           # consent
│   └── ui/               # Streamlit agentic UI
├── docs/                 # AGENTIC_DESIGN, ETHICS_LEGAL, COMPARISON
├── data/                 # SQLite memory (created on first run)
├── logs/audit/           # JSONL audit logs per session
└── main.py
```

## Verification

- **Run end-to-end**: upload a sample from `../phase1/sample_images/`, click
  **Run Agent**, watch each step appear *live* in the streaming trace
  (perception → recall → planner → tool calls → evaluator → docx),
  then download the .docx.
- **Memory recall**: run the same image twice. The second run's
  `memory.recall` event should report `count > 0`. Each completed run
  produces **exactly one** row in `data/agent_memory.db` — clicking
  👍 / 👎 *updates* the existing row's `feedback` column rather than
  inserting a duplicate.
- **PII redaction**: upload an image containing an email or CNIC. Inspect
  `data/agent_memory.db` — the row should have `pii_redacted=1` and
  `feedback=NULL`.
- **Retry loop**: upload a heavily skewed / low-contrast image. Expect the
  evaluator to flag issues and trigger one or more retries with a
  more aggressive preprocess variant.
- **Chat assistant**: after a run completes, ask the assistant questions
  like "why did you pick aggressive preprocessing?" or "what does
  line_count_delta = 0.4 mean here?". Replies should reference the actual
  numbers from this run.

## Demo

https://github.com/user-attachments/assets/2acde02d-8b5d-4dbb-ba72-d1845d32b47f

## License

MIT (see Phase 1). LightOnOCR-1B-1025 is used under its model card license.
