from __future__ import annotations

from time import perf_counter
from typing import Any

from app.agent.context import (
    classify_route,
    contextualize_query,
    extract_parameters,
    heuristic_steps,
    history_text,
)
from app.agent.prompts import ADVISOR_SYSTEM, KNOWLEDGE_SYSTEM
from app.agent.state import AgentState
from app.llm.ollama_client import OllamaClient, OllamaError
from app.llm.schemas import AdvisorDecision, PlanResult, PlanStep, ToolChoice
from app.registry.registry import ToolRegistry
from app.retrieval.hybrid import HybridRetriever
from app.sessions.manager import SessionManager
from app.tools.api_planner import build_recommendation, materialize_steps
from app.tools.knowledge_rag import KnowledgeRAG
from app.tools.system_search import system_search
from app.validation.plan import validate_plan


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
    route = classify_route(state.get("user_message") or "")
    session = _session(deps, state)
    params = extract_parameters(state.get("user_message") or "", session.extracted_parameters if session else {})
    query = contextualize_query(
        state.get("user_message") or "",
        session,
        max_messages=deps.settings.max_context_messages,
    )
    return {
        **state,
        "route": route,
        "extracted_parameters": params,
        "contextualized_query": query,
        "warnings": list(state.get("warnings") or []),
        "llm_latency_ms": 0.0,
    }


def retrieval_agent(state: AgentState, deps: AgentDependencies) -> AgentState:
    route = state.get("route") or "recommend"
    session = _session(deps, state)
    if route == "system":
        result = system_search(
            state["user_message"],
            registry=deps.registry,
            session=session,
            config=deps.config_public,
            retrieval_mode=deps.retriever.mode,
        )
        return {**state, "system_search_result": result, "retrieved_tool_ids": [], "knowledge_hits": []}

    if route == "knowledge":
        hits = deps.knowledge.search(state.get("contextualized_query") or state["user_message"], top_k=4)
        return {**state, "knowledge_hits": hits, "retrieved_tool_ids": [], "system_search_result": None}

    found = deps.retriever.search(
        state.get("contextualized_query") or state["user_message"],
        top_k=deps.settings.final_top_k,
    )
    warnings = list(state.get("warnings") or [])
    if found.warning:
        warnings.append(found.warning)
    return {
        **state,
        "retrieved_tool_ids": [c.tool_id for c in found.candidates],
        "ranking_scores": {c.tool_id: float(c.rrf_score) for c in found.candidates},
        "retrieval_mode": found.mode,
        "embedding_latency_ms": found.embedding_latency_ms,
        "retrieval_latency_ms": found.latency_ms,
        "semantic_ids": found.semantic_ids,
        "keyword_ids": found.keyword_ids,
        "warnings": warnings,
        "knowledge_hits": [],
        "system_search_result": None,
    }


def advisor_agent(state: AgentState, deps: AgentDependencies) -> AgentState:
    route = state.get("route") or "recommend"
    if route == "system":
        summary = "In-memory system status. No external API was executed."
        return {
            **state,
            "answer_summary": summary,
            "recommendations": [],
            "final_response": _pack(state, deps, "system_search", summary, [], extra={"system_search": state.get("system_search_result")}),
        }

    if route == "knowledge":
        return _knowledge_answer(state, deps)

    ids = list(state.get("retrieved_tool_ids") or [])
    tools = [t for tid in ids if (t := deps.registry.get(tid))]
    if not tools:
        summary = "No matching registered API was found. Try naming the resource (invoice, payout, payment, dispute)."
        return {
            **state,
            "answer_summary": summary,
            "recommendations": [],
            "final_response": _pack(state, deps, "api_recommendation", summary, []),
        }

    params = dict(state.get("extracted_parameters") or {})
    decision, llm_ms = _decide(state, deps, tools, params)
    params.update(decision.parameters or {})
    allowed = {t.tool_id for t in tools}

    if decision.mode == "clarify" and (decision.clarification_question or "").strip():
        summary = decision.summary or "A required value is missing."
        return {
            **state,
            "answer_summary": summary,
            "clarification_question": decision.clarification_question,
            "extracted_parameters": params,
            "llm_latency_ms": state.get("llm_latency_ms", 0.0) + llm_ms,
            "recommendations": [],
            "final_response": _pack(
                state,
                deps,
                "clarification",
                summary,
                [],
                extra={"clarification_question": decision.clarification_question, "missing_parameters": []},
            ),
        }

    steps = [s for s in decision.steps if s.tool_id in allowed]
    if decision.mode == "plan" and len(steps) >= 2:
        plan = PlanResult(
            selected_tools=[ToolChoice(tool_id=s.tool_id, parameters=params) for s in steps],
            steps=_normalize_steps(steps, params),
        )
        errors = validate_plan(plan, deps.registry)
        if errors:
            warnings = list(state.get("warnings") or [])
            warnings.extend(errors)
            state = {**state, "warnings": warnings}
            steps = []
        else:
            recs = [
                build_recommendation(deps.registry.get(s.tool_id), ToolChoice(tool_id=s.tool_id, reason=s.notes or "Plan step", parameters=params), params)
                for s in plan.steps
                if deps.registry.get(s.tool_id)
            ]
            materialized = materialize_steps(plan, deps.registry, params)
            summary = decision.summary or "Proposed a multi-step API plan. Nothing was executed."
            return {
                **state,
                "recommendations": recs,
                "multi_step_plan": materialized,
                "answer_summary": summary,
                "extracted_parameters": params,
                "llm_latency_ms": state.get("llm_latency_ms", 0.0) + llm_ms,
                "final_response": _pack(state, deps, "api_plan", summary, recs, extra={"multi_step_plan": materialized}),
            }

    chosen_ids = [tid for tid in decision.tool_ids if tid in allowed][:3] or [t.tool_id for t in tools[:3]]
    recs = []
    for i, tool_id in enumerate(chosen_ids):
        tool = deps.registry.get(tool_id)
        if not tool:
            continue
        reason = "Highest retrieval match." if i == 0 else "Alternative from hybrid retrieval."
        recs.append(build_recommendation(tool, ToolChoice(tool_id=tool_id, reason=reason, parameters=params), params))
    summary = decision.summary or "Recommended matching registered APIs. No external API was executed."
    return {
        **state,
        "recommendations": recs,
        "answer_summary": summary,
        "extracted_parameters": params,
        "llm_latency_ms": state.get("llm_latency_ms", 0.0) + llm_ms,
        "final_response": _pack(state, deps, "api_recommendation", summary, recs),
    }


def _decide(
    state: AgentState,
    deps: AgentDependencies,
    tools: list,
    params: dict[str, Any],
) -> tuple[AdvisorDecision, float]:
    heuristic = _heuristic_decision(state.get("user_message") or "", tools, params)
    if not getattr(deps.settings, "use_llm_advisor", False):
        return heuristic, 0.0
    slim = []
    for tool in tools[:5]:
        slim.append(
            {
                "tool_id": tool.tool_id,
                "name": tool.name,
                "method": tool.http_method,
                "endpoint": tool.endpoint,
                "description": (tool.description or "")[:160],
                "required": [p.name for p in tool.required_parameters()[:8]],
            }
        )
    session = _session(deps, state)
    user = (
        f"User: {state['user_message']}\n"
        f"Known parameters: {params}\n"
        f"Conversation:\n{history_text(session, deps.settings.max_context_messages)}\n"
        f"Shortlist: {slim}"
    )
    t0 = perf_counter()
    try:
        pick = deps.llm.generate_json(AdvisorDecision, system=ADVISOR_SYSTEM, user=user)
        if pick.mode == "plan" and len([s for s in pick.steps if s.tool_id]) < 2:
            pick.mode = "single"
        return pick, (perf_counter() - t0) * 1000
    except OllamaError as exc:
        warnings = list(state.get("warnings") or [])
        warnings.append(f"Planner LLM skipped ({exc}). Used retrieval ranking.")
        state["warnings"] = warnings
        return heuristic, (perf_counter() - t0) * 1000


def _heuristic_decision(query: str, tools: list, params: dict[str, Any]) -> AdvisorDecision:
    ordered = heuristic_steps(query, tools)
    if len(ordered) >= 2:
        steps = []
        for i, tool in enumerate(ordered, start=1):
            depends = [i - 1] if i > 1 else []
            steps.append(
                PlanStep(
                    step=i,
                    tool_id=tool.tool_id,
                    depends_on=depends,
                    parameters=params,
                    output_ref=f"$steps.{i}.response" if depends else "",
                    notes=f"Step {i} based on verbs in the request.",
                )
            )
        return AdvisorDecision(
            mode="plan",
            summary="Proposed a multi-step API plan from retrieved tools. Nothing was executed.",
            tool_ids=[t.tool_id for t in ordered],
            steps=steps,
            parameters=params,
        )
    return AdvisorDecision(
        mode="single",
        summary="Recommended the top matching registered APIs. No external API was executed.",
        tool_ids=[t.tool_id for t in tools[:3]],
        parameters=params,
    )


def _normalize_steps(steps: list[PlanStep], params: dict[str, Any]) -> list[PlanStep]:
    out: list[PlanStep] = []
    for i, step in enumerate(steps, start=1):
        depends = [d for d in step.depends_on if 1 <= d < i]
        if i > 1 and not depends:
            depends = [i - 1]
        out.append(
            step.model_copy(
                update={
                    "step": i,
                    "depends_on": depends,
                    "parameters": {**params, **(step.parameters or {})},
                    "output_ref": step.output_ref or (f"$steps.{depends[-1]}.response" if depends else ""),
                }
            )
        )
    return out


def _knowledge_answer(state: AgentState, deps: AgentDependencies) -> AgentState:
    hits = list(state.get("knowledge_hits") or [])
    llm_ms = 0.0
    if not hits:
        summary = "No knowledge documents are indexed. Import a PDF, Markdown, or text file, or ask for an API instead."
        return {
            **state,
            "answer_summary": summary,
            "final_response": _pack(state, deps, "knowledge", summary, []),
        }
    excerpts = "\n\n".join(
        f"[{h.get('document_name')} p.{h.get('page') or '-'}] {h.get('excerpt')}" for h in hits
    )
    summary = "Retrieved document excerpts. No external API was executed."
    if getattr(deps.settings, "use_llm_advisor", False):
        t0 = perf_counter()
        try:
            summary = deps.llm.generate_text(
                system=KNOWLEDGE_SYSTEM,
                user=f"Question: {state['user_message']}\n\nExcerpts:\n{excerpts}",
            ) or summary
        except OllamaError as exc:
            warnings = list(state.get("warnings") or [])
            warnings.append(f"Knowledge LLM skipped ({exc}). Showing retrieved excerpts.")
            state = {**state, "warnings": warnings}
            summary = "Retrieved the following document excerpts:\n\n" + excerpts
        llm_ms = (perf_counter() - t0) * 1000
    else:
        summary = "Retrieved the following document excerpts:\n\n" + excerpts
    return {
        **state,
        "answer_summary": summary,
        "llm_latency_ms": state.get("llm_latency_ms", 0.0) + llm_ms,
        "final_response": _pack(state, deps, "knowledge", summary, []),
    }


def _session(deps: AgentDependencies, state: AgentState):
    try:
        return deps.sessions.get(state.get("session_id") or "")
    except Exception:
        return None


def _pack(
    state: AgentState,
    deps: AgentDependencies,
    request_type: str,
    summary: str,
    recs: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra = extra or {}
    payload = {
        "request_type": request_type,
        "user_intent": state.get("user_message"),
        "contextualized_search_query": state.get("contextualized_query") or state.get("user_message"),
        "answer_summary": summary,
        "clarification_question": extra.get("clarification_question") or state.get("clarification_question"),
        "missing_parameters": extra.get("missing_parameters") or [],
        "recommended_apis": [] if request_type == "api_plan" else recs,
        "multi_step_plan": extra.get("multi_step_plan") or state.get("multi_step_plan") or [],
        "expected_result": {
            "label": "expected_or_documented_only",
            "note": "These are expected results from the API specification, not live execution.",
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
        "knowledge_hits": state.get("knowledge_hits") or [],
        "system_search": extra.get("system_search") or state.get("system_search_result"),
        "retrieved_candidates": {
            "total_registered_tools": deps.registry.count(),
            "semantic_candidates": state.get("semantic_ids") or [],
            "keyword_candidates": state.get("keyword_ids") or [],
            "final_shortlist": state.get("retrieved_tool_ids") or [],
            "selected": [r.get("tool_id") for r in recs],
            "ranking_scores": state.get("ranking_scores") or {},
            "retrieval_mode": state.get("retrieval_mode") or deps.retriever.mode,
            "retrieval_latency_ms": state.get("retrieval_latency_ms"),
            "embedding_latency_ms": state.get("embedding_latency_ms"),
        },
        "agents": ["router", "retriever", "advisor"],
        "disclaimer": "API responses shown here are expected results from specifications, not live execution.",
    }
    return payload
