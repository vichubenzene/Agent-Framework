from __future__ import annotations

from typing import Any

from app.registry.registry import ToolRegistry
from app.sessions.models import ChatSession

SAFE_CONFIG_KEYS = {
    "ollama_model",
    "ollama_base_url",
    "ollama_embedding_model",
    "max_chat_sessions",
    "max_context_messages",
    "semantic_top_k",
    "keyword_top_k",
    "final_top_k",
    "max_top_k",
    "rrf_k",
    "api_execution_enabled",
}


def system_search(
    query: str,
    *,
    registry: ToolRegistry,
    session: ChatSession | None,
    config: dict[str, Any],
    retrieval_mode: str,
) -> dict[str, Any]:
    q = query.lower()
    tools = registry.list_tools()
    result: dict[str, Any] = {
        "query": query,
        "note": "System Search reports recommendation-generation status only. No external APIs are executed.",
        "matches": [],
    }
    if any(tok in q for tok in ("how many", "count", "registered")):
        result["matches"].append({"type": "registry_count", "tool_count": len(tools), "services": registry.services()})
    if "service" in q:
        result["matches"].append({"type": "services", "services": registry.services()})
    if "categor" in q:
        result["matches"].append({"type": "categories", "categories": registry.categories()})
    keyword = q
    for token in ("what", "which", "available", "tools", "api", "apis", "for"):
        keyword = keyword.replace(token, " ")
    needles = [n for n in keyword.split() if len(n) > 2]
    if needles:
        hits = []
        for tool in tools:
            blob = tool.searchable_text().lower()
            if any(n in blob for n in needles):
                hits.append(
                    {
                        "tool_id": tool.tool_id,
                        "name": tool.name,
                        "method": tool.http_method,
                        "endpoint": tool.endpoint,
                        "category": tool.category,
                    }
                )
            if len(hits) >= 20:
                break
        if hits:
            result["matches"].append({"type": "tools", "tools": hits})
    if session and any(tok in q for tok in ("previous", "last", "recommended", "status", "trace", "shortlist")):
        result["matches"].append(
            {
                "type": "session",
                "session_id": session.id,
                "previous_recommendations": session.previous_recommendations[-3:],
                "recent_traces": session.traces[-3:],
                "execution_status": "not_executed",
            }
        )
    if "config" in q or "setting" in q:
        result["matches"].append(
            {
                "type": "config",
                "safe_config": {k: config.get(k) for k in SAFE_CONFIG_KEYS},
                "retrieval_mode": retrieval_mode,
            }
        )
    if not result["matches"]:
        result["matches"].append(
            {
                "type": "overview",
                "tool_count": len(tools),
                "services": registry.services(),
                "categories": registry.categories()[:20],
            }
        )
    return result
