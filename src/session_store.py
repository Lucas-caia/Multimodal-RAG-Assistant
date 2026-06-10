from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass, asdict
from threading import RLock
from typing import Any

DEFAULT_SESSION_ID = "main"
MAX_HISTORY_MESSAGES = int(os.getenv("CHAT_HISTORY_MAX_MESSAGES", "10"))
MAX_MESSAGE_CHARS = int(os.getenv("CHAT_HISTORY_MAX_MESSAGE_CHARS", "1800"))
SESSION_TTL_SECONDS = int(os.getenv("CHAT_HISTORY_TTL_SECONDS", "7200"))


@dataclass
class ChatHistoryMessage:
    role: str
    content: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["created_at_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.created_at))
        return payload


class InMemorySessionStore:
    """Histórico simples em memória para uma conversa ativa por navegador.

    O projeto não possui login, registro nem lista de conversas. Por isso, o front mantém
    um único session_id local e o backend usa este store apenas para preservar contexto
    entre turnos da mesma conversa.
    """

    def __init__(
        self,
        *,
        max_messages: int = MAX_HISTORY_MESSAGES,
        max_message_chars: int = MAX_MESSAGE_CHARS,
        ttl_seconds: int = SESSION_TTL_SECONDS,
    ) -> None:
        self.max_messages = max(2, max_messages)
        self.max_message_chars = max(300, max_message_chars)
        self.ttl_seconds = max(300, ttl_seconds)
        self._lock = RLock()
        self._sessions: dict[str, list[ChatHistoryMessage]] = {}
        self._last_seen: dict[str, float] = {}

    def normalize_session_id(self, session_id: str | None = None) -> str:
        raw = (session_id or DEFAULT_SESSION_ID).strip()
        if not raw:
            return DEFAULT_SESSION_ID
        cleaned = re.sub(r"[^a-zA-Z0-9_.:-]", "-", raw)[:80]
        return cleaned or DEFAULT_SESSION_ID

    def new_session_id(self) -> str:
        return f"session-{uuid.uuid4().hex}"

    def get_history(self, session_id: str | None = None) -> list[dict[str, Any]]:
        sid = self.normalize_session_id(session_id)
        with self._lock:
            self._purge_expired_locked()
            self._last_seen[sid] = time.time()
            return [message.to_dict() for message in self._sessions.get(sid, [])]

    def append(self, session_id: str | None, role: str, content: str) -> str:
        sid = self.normalize_session_id(session_id)
        normalized_role = "assistant" if role == "assistant" else "user"
        normalized_content = self._normalize_content(content)

        if not normalized_content:
            return sid

        with self._lock:
            self._purge_expired_locked()
            self._sessions.setdefault(sid, []).append(
                ChatHistoryMessage(
                    role=normalized_role,
                    content=normalized_content,
                    created_at=time.time(),
                )
            )
            self._sessions[sid] = self._sessions[sid][-self.max_messages :]
            self._last_seen[sid] = time.time()
        return sid

    def append_turn(self, session_id: str | None, user_content: str, assistant_content: str) -> str:
        sid = self.append(session_id, "user", user_content)
        self.append(sid, "assistant", assistant_content)
        return sid

    def clear(self, session_id: str | None = None) -> dict[str, Any]:
        sid = self.normalize_session_id(session_id)
        with self._lock:
            removed = len(self._sessions.get(sid, []))
            self._sessions.pop(sid, None)
            self._last_seen.pop(sid, None)
        return {"session_id": sid, "removed_messages": removed}

    def snapshot(self, session_id: str | None = None) -> dict[str, Any]:
        sid = self.normalize_session_id(session_id)
        history = self.get_history(sid)
        return {
            "session_id": sid,
            "count": len(history),
            "max_messages": self.max_messages,
            "messages": history,
        }

    def _normalize_content(self, content: str) -> str:
        text = re.sub(r"\s+", " ", content or "").strip()
        if len(text) > self.max_message_chars:
            text = text[: self.max_message_chars].rsplit(" ", 1)[0].strip() + "..."
        return text

    def _purge_expired_locked(self) -> None:
        now = time.time()
        expired = [sid for sid, seen in self._last_seen.items() if now - seen > self.ttl_seconds]
        for sid in expired:
            self._sessions.pop(sid, None)
            self._last_seen.pop(sid, None)


_session_store = InMemorySessionStore()


def get_session_store() -> InMemorySessionStore:
    return _session_store
