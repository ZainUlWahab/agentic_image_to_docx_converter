"""
Google Gemini client — wraps google-generativeai for structured JSON output.

Why JSON mode? The planner and evaluator must return strictly-typed objects
(strategy, quality report). Free-form text would require flaky regex parsing.
Gemini supports response_schema + response_mime_type='application/json' which
lets us round-trip Pydantic models cleanly.

API key resolution (in order):
  1. Streamlit secrets (st.secrets["GEMINI_API_KEY"]) — for cloud deploy
  2. Environment variable GEMINI_API_KEY (loaded from .env locally)

If no key is available, the client falls back to a deterministic 'offline mode'
that returns sensible default plans/evaluations. This keeps the demo runnable
without an API key (though learning quality will be worse).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()


def _resolve_key() -> Optional[str]:
    try:
        import streamlit as st  # type: ignore
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"])
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY")


def _resolve_model() -> str:
    try:
        import streamlit as st  # type: ignore
        if hasattr(st, "secrets") and "GEMINI_MODEL" in st.secrets:
            return str(st.secrets["GEMINI_MODEL"])
    except Exception:
        pass
    return os.getenv("GEMINI_MODEL", "gemini-1.5-flash")


@dataclass(frozen=True)
class LLMResponse:
    json_obj: dict
    raw_text: str
    used_fallback: bool


class GeminiClient:
    def __init__(self) -> None:
        self.api_key = _resolve_key()
        self.model_name = _resolve_model()
        self._model = None
        self._cache: dict[str, dict] = {}
        self.online = bool(self.api_key)
        if self.online:
            try:
                import google.generativeai as genai  # type: ignore
                genai.configure(api_key=self.api_key)
                self._model = genai.GenerativeModel(self.model_name)
            except Exception:
                self.online = False
                self._model = None

    def _cache_key(self, system: str, user: str, schema: dict) -> str:
        h = hashlib.sha256()
        h.update(system.encode("utf-8"))
        h.update(b"\x00")
        h.update(user.encode("utf-8"))
        h.update(b"\x00")
        h.update(json.dumps(schema, sort_keys=True).encode("utf-8"))
        return h.hexdigest()

    def generate_json(
        self,
        system: str,
        user: str,
        schema: dict,
        fallback: dict,
    ) -> LLMResponse:
        """Send a structured JSON request. Falls back to `fallback` if offline."""
        ck = self._cache_key(system, user, schema)
        if ck in self._cache:
            return LLMResponse(json_obj=self._cache[ck], raw_text="<cached>", used_fallback=False)

        if not self.online or self._model is None:
            self._cache[ck] = fallback
            return LLMResponse(json_obj=fallback, raw_text="<offline>", used_fallback=True)

        try:
            resp = self._model.generate_content(
                [system, user],
                generation_config={
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                    "temperature": 0.2,
                },
            )
            text = resp.text or ""
            obj = json.loads(text)
            self._cache[ck] = obj
            return LLMResponse(json_obj=obj, raw_text=text, used_fallback=False)
        except Exception as e:
            fb = dict(fallback)
            fb.setdefault("_llm_error", str(e))
            self._cache[ck] = fb
            return LLMResponse(json_obj=fb, raw_text=str(e), used_fallback=True)


_client_singleton: Optional[GeminiClient] = None


def get_client() -> GeminiClient:
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = GeminiClient()
    return _client_singleton
