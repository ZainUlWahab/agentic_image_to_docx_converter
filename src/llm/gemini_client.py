"""
Google Gemini client — uses the *new* unified `google-genai` library
(the old `google-generativeai` SDK is deprecated as of 2025).

Two capabilities exposed:

  generate_json(system, user, schema, fallback)
      Single-shot structured-JSON request used by planner + evaluator.
      Returns LLMResponse with a parsed dict.

  create_chat(system_instruction) / chat_send(chat, message)
      Multi-turn chat session used by the post-run Q&A panel.

API key resolution (in order):
  1. Streamlit secrets (st.secrets["GEMINI_API_KEY"]) — for cloud deploy
  2. Environment variable GEMINI_API_KEY (loaded from .env locally)

If no key is available, the client falls back to a deterministic offline
mode: structured calls return the supplied fallback, and chat returns a
helpful "configure GEMINI_API_KEY" message.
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
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


@dataclass(frozen=True)
class LLMResponse:
    json_obj: dict
    raw_text: str
    used_fallback: bool


class GeminiClient:
    def __init__(self) -> None:
        self.api_key = _resolve_key()
        self.model_name = _resolve_model()
        self._cache: dict[str, dict] = {}
        self.online = bool(self.api_key)
        self._client = None
        self._types = None
        if self.online:
            try:
                from google import genai  # type: ignore
                from google.genai import types  # type: ignore
                self._client = genai.Client(api_key=self.api_key)
                self._types = types
            except Exception:
                self.online = False
                self._client = None
                self._types = None

    # ----- structured JSON ----- #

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
        ck = self._cache_key(system, user, schema)
        if ck in self._cache:
            return LLMResponse(json_obj=self._cache[ck], raw_text="<cached>", used_fallback=False)

        if not self.online or self._client is None or self._types is None:
            self._cache[ck] = fallback
            return LLMResponse(json_obj=fallback, raw_text="<offline>", used_fallback=True)

        try:
            cfg = self._types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.2,
            )
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=user,
                config=cfg,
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

    # ----- multi-turn chat ----- #

    def create_chat(self, system_instruction: str):
        """Return a Chat object (or None if offline). Caller passes it to chat_send()."""
        if not self.online or self._client is None or self._types is None:
            return None
        try:
            cfg = self._types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.4,
            )
            return self._client.chats.create(model=self.model_name, config=cfg)
        except Exception:
            return None

    def chat_send(self, chat, message: str) -> str:
        if chat is None:
            return ("⚠️ LLM offline. Configure GEMINI_API_KEY in `.env` "
                    "(or Streamlit secrets) to enable the chat assistant.")
        try:
            resp = chat.send_message(message)
            return getattr(resp, "text", "") or "(empty response)"
        except Exception as e:
            return f"(error talking to model: {e})"


_client_singleton: Optional[GeminiClient] = None


def get_client() -> GeminiClient:
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = GeminiClient()
    return _client_singleton
