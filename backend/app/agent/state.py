from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    session_id: str
    user_message: str
    request_id: str
    route: str
    retrieved_tool_ids: list[str]
    ranking_scores: dict[str, float]
    retrieval_mode: str
    embedding_latency_ms: float
    retrieval_latency_ms: float
    recommendations: list[dict[str, Any]]
    answer_summary: str
    warnings: list[str]
    llm_latency_ms: float
    final_response: dict[str, Any]
