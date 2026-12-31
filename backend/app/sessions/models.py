from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ChatMessage(BaseModel):
    role: str
    content: str
    created_at: datetime = Field(default_factory=utcnow)
    payload: dict[str, Any] | None = None


class ChatSession(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str = "New chat"
    created_at: datetime = Field(default_factory=utcnow)
    last_accessed_at: datetime = Field(default_factory=utcnow)
    messages: list[ChatMessage] = Field(default_factory=list)
    objective: str = ""
    entities: dict[str, Any] = Field(default_factory=dict)
    extracted_parameters: dict[str, Any] = Field(default_factory=dict)
    pending_clarification: str | None = None
    previous_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    previous_plans: list[dict[str, Any]] = Field(default_factory=list)
    traces: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""
