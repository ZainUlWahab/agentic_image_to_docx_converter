"""
PII content scanner — runs before any extracted text is written to long-term
memory. Implements the data-protection / PECA 2016 awareness requirement:
the agent must NOT silently retain personally identifiable text from
user-uploaded documents.

Detects (Pakistan + international patterns):
  - Email addresses
  - Phone numbers (PK +92 / international / local)
  - CNIC (13-digit Pakistani national ID, with or without dashes)
  - Credit card numbers (Luhn-validated 13-19 digit sequences)
  - IBAN-like codes

If any pattern matches, the long-term memory writer stores ONLY the image
profile + chosen strategy + quality score, NOT the raw OCR text. The audit
log records that redaction occurred (but not the matched content).
"""
from __future__ import annotations

import re
from dataclasses import dataclass


_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone_pk": re.compile(r"(?:\+92|0092|0)?3\d{2}[\s-]?\d{7}\b"),
    "phone_intl": re.compile(r"\+\d{1,3}[\s-]?\d{6,12}\b"),
    "cnic": re.compile(r"\b\d{5}-?\d{7}-?\d\b"),
    "cc_candidate": re.compile(r"\b(?:\d[\s-]?){13,19}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
}


def _luhn(num: str) -> bool:
    digits = [int(c) for c in num if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    s, alt = 0, False
    for d in reversed(digits):
        if alt:
            d *= 2
            if d > 9: d -= 9
        s += d
        alt = not alt
    return s % 10 == 0


@dataclass(frozen=True)
class ScanResult:
    has_pii: bool
    matched_kinds: list[str]


def scan(text: str) -> ScanResult:
    """Return whether `text` contains likely PII, and which categories matched."""
    if not text:
        return ScanResult(has_pii=False, matched_kinds=[])
    matched: list[str] = []
    for kind, pat in _PATTERNS.items():
        m = pat.search(text)
        if not m:
            continue
        if kind == "cc_candidate":
            if _luhn(m.group(0)):
                matched.append("credit_card")
            continue
        matched.append(kind)
    return ScanResult(has_pii=bool(matched), matched_kinds=matched)
