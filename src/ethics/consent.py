"""
Consent + data retention notice. Shown in the UI before any image is processed.

Required by guidelines:
  - Slide 15: Legal aspects — data protection, user rights
  - Slide 16: IPR + GDPR mindset
  - Slide 18: Computer contracts — terms of service, user agreement
"""
from __future__ import annotations


CONSENT_TEXT = """\
**Data & Processing Notice**

By uploading an image to this agentic document converter you acknowledge that:

1. **Local processing**. The OCR model (LightOnOCR-1B) runs locally; your image
   is **not** sent to any third-party OCR service.
2. **LLM reasoning**. The agent's planner and evaluator send small, structured
   summaries (image quality metrics, attempted strategies, quality issues) to
   the Google Gemini API for decision-making. **Raw OCR text is never sent.**
3. **Memory**. With your consent, the agent stores the image *profile* (DPI,
   contrast, skew, font size) and the chosen *strategy* + final quality score
   in a local SQLite database to learn from past runs across sessions. If our
   PII scanner detects sensitive content (emails, phone numbers, CNIC, card
   numbers), the run metadata is stored **without** any extracted text.
4. **Your rights**. You can: clear stored memory at any time from the sidebar,
   refuse memory persistence (session-only mode), override any agent decision,
   or stop the agent mid-run.
5. **Generated documents**. Output .docx files are downloaded to your machine
   only. They are not retained on the server.

This notice is informational and does not constitute legal advice.
"""


def consent_summary() -> str:
    return CONSENT_TEXT
