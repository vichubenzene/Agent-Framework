from __future__ import annotations

from collections import deque
from threading import RLock
from time import perf_counter
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class TraceRecord(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str | None = None
    timestamp: float = Field(default_factory=perf_counter)
    request_type: str | None = None
    retrieval_mode: str | None = None
    total_tool_count: int = 0
    retrieved_candidate_ids: list[str] = Field(default_factory=list)
    selected_tool_ids: list[str] = Field(default_factory=list)
    ranking_scores: dict[str, float] = Field(default_factory=dict)

    @field_validator("ranking_scores", mode="before")
    @classmethod
    def _coerce_scores(cls, value: object) -> dict[str, float]:
        if not isinstance(value, dict):
            return {}
        out: dict[str, float] = {}
        for key, raw in value.items():
            try:
                out[str(key)] = float(raw)
            except (TypeError, ValueError):
                continue
        return out
    embedding_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    validation_ok: bool = True
    retry_count: int = 0
    total_processing_ms: float = 0.0
    recommendation_status: str = "ok"
    error_category: str | None = None
    semantic_ids: list[str] = Field(default_factory=list)
    keyword_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class InMemoryObservability:
    def __init__(self, maxlen: int = 200) -> None:
        self._lock = RLock()
        self._items: deque[TraceRecord] = deque(maxlen=maxlen)

    def add(self, trace: TraceRecord) -> TraceRecord:
        with self._lock:
            self._items.append(trace)
            return trace

    def recent(self, limit: int = 20) -> list[TraceRecord]:
        with self._lock:
            return list(self._items)[-limit:]
