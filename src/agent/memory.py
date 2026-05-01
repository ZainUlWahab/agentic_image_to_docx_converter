"""
Two-tier memory for the agent.

  Short-term: in-memory dict keyed by session id, holding the running scratchpad
              for the current image (profile, attempted strategies, scores).

  Long-term:  SQLite at phase2/data/agent_memory.db with one row per completed run.
              recall(profile) returns top-k similar past runs by cosine similarity
              over a normalized profile feature vector — this is what makes the
              agent a 'learning agent' rather than just goal-based.

Profile features used for kNN:
  [dpi_estimate, contrast, abs(skew_angle), text_density, est_font_size, noise_level]
Each is min-max normalized using running stats stored in the same DB.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


_DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "agent_memory.db"


def _ensure_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


@dataclass
class ShortTermMemory:
    session_id: str
    profile: Dict[str, Any] = field(default_factory=dict)
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    final_score: Optional[float] = None

    def add_attempt(self, strategy: Dict[str, Any], score: float, issues: List[str]) -> None:
        self.attempts.append({
            "strategy": strategy,
            "score": score,
            "issues": issues,
            "ts": time.time(),
        })


@dataclass(frozen=True)
class RecallEntry:
    profile: Dict[str, Any]
    strategy: Dict[str, Any]
    score: float
    feedback: Optional[str]
    similarity: float


PROFILE_KEYS = (
    "dpi_estimate",
    "contrast",
    "skew_angle_abs",
    "text_density",
    "est_font_size",
    "noise_level",
)


def _vectorize(profile: Dict[str, Any]) -> np.ndarray:
    return np.array([float(profile.get(k, 0.0)) for k in PROFILE_KEYS], dtype=np.float64)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class LongTermMemory:
    def __init__(self, db_path: Path | str = _DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        _ensure_dir(self.db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as cx:
            cx.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    strategy_json TEXT NOT NULL,
                    score REAL NOT NULL,
                    feedback TEXT,
                    pii_redacted INTEGER DEFAULT 0,
                    ts REAL NOT NULL
                )
            """)
            cx.commit()

    def write(
        self,
        session_id: str,
        profile: Dict[str, Any],
        strategy: Dict[str, Any],
        score: float,
        feedback: Optional[str],
        pii_redacted: bool,
    ) -> int:
        with self._connect() as cx:
            cur = cx.execute(
                "INSERT INTO runs (session_id, profile_json, strategy_json, score, feedback, pii_redacted, ts) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    json.dumps(profile),
                    json.dumps(strategy),
                    float(score),
                    feedback,
                    1 if pii_redacted else 0,
                    time.time(),
                ),
            )
            cx.commit()
            return int(cur.lastrowid)

    def update_feedback(self, row_id: int, feedback: Optional[str]) -> bool:
        """Update the feedback column for an existing run row. Returns True on success."""
        if row_id is None or row_id <= 0:
            return False
        with self._connect() as cx:
            cur = cx.execute("UPDATE runs SET feedback = ? WHERE id = ?", (feedback, int(row_id)))
            cx.commit()
            return cur.rowcount > 0

    def recall(self, profile: Dict[str, Any], k: int = 3, min_score: float = 0.0) -> List[RecallEntry]:
        """Return top-k past runs whose profile is most similar to the given one."""
        target = _vectorize(profile)
        with self._connect() as cx:
            rows = cx.execute(
                "SELECT profile_json, strategy_json, score, feedback FROM runs WHERE score >= ?",
                (min_score,),
            ).fetchall()

        scored: List[RecallEntry] = []
        for prof_j, strat_j, score, fb in rows:
            try:
                p = json.loads(prof_j)
                s = json.loads(strat_j)
            except json.JSONDecodeError:
                continue
            sim = _cosine(target, _vectorize(p))
            scored.append(RecallEntry(profile=p, strategy=s, score=float(score),
                                      feedback=fb, similarity=sim))
        scored.sort(key=lambda e: e.similarity, reverse=True)
        return scored[:k]

    def all_entries(self) -> List[Dict[str, Any]]:
        with self._connect() as cx:
            rows = cx.execute(
                "SELECT id, session_id, profile_json, strategy_json, score, feedback, pii_redacted, ts "
                "FROM runs ORDER BY ts DESC"
            ).fetchall()
        out = []
        for r in rows:
            out.append({
                "id": r[0], "session_id": r[1],
                "profile": json.loads(r[2]), "strategy": json.loads(r[3]),
                "score": r[4], "feedback": r[5], "pii_redacted": bool(r[6]), "ts": r[7],
            })
        return out
