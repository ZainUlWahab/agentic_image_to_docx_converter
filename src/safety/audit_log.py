"""
Append-only JSONL audit log. Required by guideline slide 32 (Logging,
Override, Explainability).

One file per session at logs/audit/<session_id>.jsonl. Every perception,
plan, tool call, evaluation, HITL decision, and learning write is recorded
with timestamp + event_type. The UI streams the latest events into the
'reasoning trace' panel.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


_LOG_DIR = Path(__file__).resolve().parents[2] / "logs" / "audit"


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


class AuditLog:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = _LOG_DIR / f"{session_id}.jsonl"
        self.events: list[dict] = []

    def log(self, event_type: str, payload: Any) -> dict:
        evt = {
            "ts": time.time(),
            "session_id": self.session_id,
            "event_type": event_type,
            "payload": _to_jsonable(payload),
        }
        self.events.append(evt)
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(evt, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return evt

    def tail(self, n: int = 50) -> list[dict]:
        return list(self.events[-n:])
