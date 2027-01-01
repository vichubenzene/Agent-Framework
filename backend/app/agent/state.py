from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    session_id: str
    user_message: str
    request_id: str
    route: str
    contextualized_query: str
    extracted_parameters: dict[str, Any]
    retrieved_tool_ids: list[str]
    ranking_scores: dict[str, float]
    retrieval_mode: str
    embedding_latency_ms: float
    retrieval_latency_ms: float
    semantic_ids: list[str]
    keyword_ids: list[str]
    knowledge_hits: list[dict[str, Any]]
    system_search_result: dict[str, Any] | None
    recommendations: list[dict[str, Any]]
    multi_step_plan: list[dict[str, Any]]
    clarification_question: str | None
    answer_summary: str
    warnings: list[str]
    llm_latency_ms: float
    final_response: dict[str, Any]
