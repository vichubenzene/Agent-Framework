from __future__ import annotations

from threading import RLock
from typing import Any

from app.sessions.models import ChatMessage, ChatSession, utcnow


class SessionLimitError(Exception):
    def __init__(self, message: str, sessions: list[ChatSession]) -> None:
        super().__init__(message)
        self.sessions = sessions


class SessionNotFoundError(Exception):
    pass


class SessionManager:
    def __init__(self, max_sessions: int = 5, max_traces: int = 100) -> None:
        self.max_sessions = max_sessions
        self.max_traces = max_traces
        self._lock = RLock()
        self._sessions: dict[str, ChatSession] = {}
        self._session_locks: dict[str, RLock] = {}

    def list_sessions(self) -> list[ChatSession]:
        with self._lock:
            return sorted(self._sessions.values(), key=lambda s: s.last_accessed_at, reverse=True)

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def create(self, title: str | None = None) -> ChatSession:
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                raise SessionLimitError(
                    "Maximum of 5 chat sessions already exist. Delete an existing chat before creating another.",
                    list(self._sessions.values()),
                )
            session = ChatSession(title=title or "New chat")
            self._sessions[session.id] = session
            self._session_locks[session.id] = RLock()
            return session

    def get(self, session_id: str) -> ChatSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                raise SessionNotFoundError(session_id)
            session.last_accessed_at = utcnow()
            return session

    def lock_for(self, session_id: str) -> RLock:
        with self._lock:
            lock = self._session_locks.get(session_id)
            if not lock:
                raise SessionNotFoundError(session_id)
            return lock

    def update(self, session_id: str, **fields: Any) -> ChatSession:
        session = self.get(session_id)
        with self.lock_for(session_id):
            for key, value in fields.items():
                if value is not None and hasattr(session, key):
                    setattr(session, key, value)
            session.last_accessed_at = utcnow()
            return session

    def delete(self, session_id: str) -> None:
        with self._lock:
            if session_id not in self._sessions:
                raise SessionNotFoundError(session_id)
            del self._sessions[session_id]
            self._session_locks.pop(session_id, None)

    def clear(self, session_id: str) -> ChatSession:
        session = self.get(session_id)
        with self.lock_for(session_id):
            session.messages = []
            session.objective = ""
            session.entities = {}
            session.extracted_parameters = {}
            session.pending_clarification = None
            session.previous_recommendations = []
            session.previous_plans = []
            session.traces = []
            session.summary = ""
            session.last_accessed_at = utcnow()
            return session

    def add_message(self, session_id: str, message: ChatMessage) -> None:
        session = self.get(session_id)
        with self.lock_for(session_id):
            session.messages.append(message)
            session.last_accessed_at = utcnow()
            if session.title == "New chat" and message.role == "user":
                session.title = message.content[:48]

    def add_trace(self, session_id: str, trace: dict[str, Any]) -> None:
        session = self.get(session_id)
        with self.lock_for(session_id):
            session.traces.append(trace)
            if len(session.traces) > self.max_traces:
                session.traces = session.traces[-self.max_traces :]
