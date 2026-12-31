from __future__ import annotations

from time import perf_counter
from typing import Any

from app.agent.prompts import ADVISOR_SYSTEM, ROUTER_HINTS
from app.agent.state import AgentState
from app.llm.ollama_client import OllamaClient, OllamaError
from app.llm.schemas import AdvisorPick, ToolChoice
from app.registry.registry import ToolRegistry
from app.retrieval.hybrid import HybridRetriever
from app.sessions.manager import SessionManager
from app.tools.api_planner import build_recommendation
from app.tools.knowledge_rag import KnowledgeRAG
from app.tools.system_search import system_search


class AgentDependencies:
    def __init__(
        self,
        llm: OllamaClient,
        retriever: HybridRetriever,
        registry: ToolRegistry,
        sessions: SessionManager,
        knowledge: KnowledgeRAG,
        settings: Any,
        config_public: dict[str, Any],
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.registry = registry
        self.sessions = sessions
        self.knowledge = knowledge
        self.settings = settings
        self.config_public = config_public


def router_agent(state: AgentState, deps: AgentDependencies) -> AgentState:
    text = (state.get("user_message") or "").lower()
    if any(hint in text for hint in ROUTER_HINTS):
        route = "system"
    else:
        route = "recommend"
    return {**state, "route": route, "warnings": list(state.get("warnings") or []), "llm_latency_ms": 0.0}


def retrieval_agent(state: AgentState, deps: AgentDependencies) -> AgentState:
    if state.get("route") == "system":
        session = deps.sessions.get(state["session_id"])
        result = system_search(
            state["user_message"],
            registry=deps.registry,
            session=session,
            config=deps.config_public,
            retrieval_mode=deps.retriever.mode,
        )
        summary = "In-memory system status. No external API was executed."
        return {
            **state,
            "answer_summary": summary,
            "recommendations": [],
            "final_response": _pack(
                state,
                deps,
                request_type="system_search",
                summary=summary,
                recs=[],
                extra={"system_search": result},
            ),
        }

    found = deps.retriever.search(state["user_message"], top_k=deps.settings.final_top_k)
    ids = [c.tool_id for c in found.candidates]
    scores = {c.tool_id: float(c.rrf_score) for c in found.candidates}
    warnings = list(state.get("warnings") or [])
    if found.warning:
        warnings.append(found.warning)
    return {
        **state,
        "retrieved_tool_ids": ids,
        "ranking_scores": scores,
        "retrieval_mode": found.mode,
        "embedding_latency_ms": found.embedding_latency_ms,
        "retrieval_latency_ms": found.latency_ms,
        "warnings": warnings,
    }


def advisor_agent(state: AgentState, deps: AgentDependencies) -> AgentState:
    if state.get("final_response"):
        return state

    ids = list(state.get("retrieved_tool_ids") or [])
    if not ids:
        summary = "No matching registered API was found. Try naming the PayPal resource (invoice, payout, payment, dispute)."
        return {
            **state,
            "answer_summary": summary,
            "recommendations": [],
            "final_response": _pack(state, deps, "api_recommendation", summary, []),
        }

    chosen = ids[:3]
    summary = "Recommended the top matching registered APIs. No external API was executed."
    llm_ms = 0.0
    if getattr(deps.settings, "use_llm_advisor", False):
        t0 = perf_counter()
        try:
            slim = []
            for tool_id in ids[:5]:
                tool = deps.registry.get(tool_id)
                if not tool:
                    continue
                slim.append(
                    {
                        "tool_id": tool.tool_id,
                        "name": tool.name,
                        "method": tool.http_method,
                        "endpoint": tool.endpoint,
                        "description": (tool.description or "")[:180],
                    }
                )
            pick = deps.llm.generate_json(
                AdvisorPick,
                system=ADVISOR_SYSTEM,
                user=f"User: {state['user_message']}\nShortlist: {slim}",
            )
            allowed = set(ids)
            llm_ids = [tool_id for tool_id in pick.tool_ids if tool_id in allowed]
            if llm_ids:
                chosen = llm_ids[:3]
            if pick.summary.strip():
                summary = pick.summary.strip()
        except OllamaError as exc:
            warnings = list(state.get("warnings") or [])
            warnings.append(f"Advisor LLM skipped ({exc}). Used retrieval ranking instead.")
            state = {**state, "warnings": warnings}
        llm_ms = (perf_counter() - t0) * 1000

    recs = []
    for tool_id in chosen:
        tool = deps.registry.get(tool_id)
        if not tool:
            continue
        recs.append(
            build_recommendation(
                tool,
                ToolChoice(tool_id=tool.tool_id, reason="Selected by the advisor agent from hybrid retrieval."),
                {},
            )
        )
    if not recs:
        summary = "No matching registered API was found."
    return {
        **state,
        "recommendations": recs,
        "answer_summary": summary,
        "llm_latency_ms": state.get("llm_latency_ms", 0.0) + llm_ms,
        "final_response": _pack(state, deps, "api_recommendation", summary, recs),
    }


def _pack(
    state: AgentState,
    deps: AgentDependencies,
    request_type: str,
    summary: str,
    recs: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "request_type": request_type,
        "user_intent": state.get("user_message"),
        "contextualized_search_query": state.get("user_message"),
        "answer_summary": summary,
        "clarification_question": None,
        "missing_parameters": [],
        "recommended_apis": recs,
        "multi_step_plan": [],
        "expected_result": {
            "label": "expected_or_documented_only",
            "note": "API recommendation mode — no external API operations are executed.",
            "items": [
                {
                    "tool_id": r.get("tool_id"),
                    "expected_status_code": r.get("expected_status_code"),
                    "response_source": r.get("response_source"),
                    "body": r.get("expected_response_body"),
                }
                for r in recs
            ],
        },
        "result_provenance": "local_recommendation",
        "warnings": state.get("warnings") or [],
        "knowledge_hits": [],
        "system_search": (extra or {}).get("system_search"),
        "retrieved_candidates": {
            "total_registered_tools": deps.registry.count(),
            "semantic_candidates": [],
            "keyword_candidates": [],
            "final_shortlist": state.get("retrieved_tool_ids") or [],
            "selected": [r.get("tool_id") for r in recs],
            "ranking_scores": state.get("ranking_scores") or {},
            "retrieval_mode": state.get("retrieval_mode") or deps.retriever.mode,
            "retrieval_latency_ms": state.get("retrieval_latency_ms"),
            "embedding_latency_ms": state.get("embedding_latency_ms"),
        },
        "agents": ["router", "retriever", "advisor"],
        "disclaimer": "API recommendation mode — no external API operations are executed.",
    }
    return payload
